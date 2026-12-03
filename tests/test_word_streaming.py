import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from audio_io import FullDuplexAudioEngine, KyutaiMLXTTSEngine, WordStreamBuffer, create_tts_engine, default_tts_backend
from spoken_text import estimate_word_duration_s


def test_words_emit_at_whitespace_across_delta_and_markup_boundaries():
    buf = WordStreamBuffer()
    assert buf.push("**Hel") == []
    assert buf.push("lo**  “I") == ["Hello"]
    assert buf.push("’m” <tag attr=") == ['"I\'m"']
    assert buf.push("'hidden'>here [no") == ["here"]
    assert buf.push(" speech]now") == []
    assert buf.flush() == ["now"]
    assert buf.flush() == []


def test_emit_punctuated_word_without_splitting_a_title_or_decimal():
    buf = WordStreamBuffer()
    assert buf.push("Dr.") == []
    assert buf.push(" Jones approved.") == ["Dr.", "Jones", "approved."]
    assert buf.push(" Pay 3.") == ["Pay"]
    assert not buf.ends_sentence()
    assert buf.push("14 today?") == ["three", "point", "one", "four", "today?"]
    assert buf.push(" Great!") == ["Great!"]
    assert buf.flush() == []


def test_sentence_deadline_closes_turn_while_main_thread_is_busy():
    audio = FullDuplexAudioEngine(tts_engine=KyutaiMLXTTSEngine(), use_aec=False)
    audio.enqueue_word("Approved.")
    turn = audio._word_turn
    audio.update_sentence_deadline(True)
    assert turn.get_nowait() == "Approved."
    assert turn.get(timeout=1) is None
    audio.enqueue_word("New")
    assert audio._word_turn is not turn
    audio.stop()


def test_scheduled_device_audio_counts_toward_unheard_time_until_dac_finishes(monkeypatch):
    audio = FullDuplexAudioEngine(use_aec=False)
    monkeypatch.setattr("audio_io.time.perf_counter", lambda: 10.0)
    audio._out_ring.append((np.ones(240), "Yesterday"))
    audio._out_buffered_samples = 240
    timing = SimpleNamespace(currentTime=1.0, outputBufferDacTime=1.05)
    audio._output_callback(np.zeros((240, 1)), 240, timing, SimpleNamespace(output_underflow=False))
    assert not audio.is_speaking and audio.is_playing
    assert audio.unheard_committed_seconds == pytest.approx(0.06, abs=1e-4)
    monkeypatch.setattr("audio_io.time.perf_counter", lambda: 10.07)
    assert not audio.is_playing
    assert audio.unheard_committed_seconds == 0.0


@pytest.mark.parametrize("voice", ["expresso/example.wav", "ears/example.wav", "/tmp/local.wav", "hf://user/model/x"])
def test_rejects_unlisted_voices_before_model_load(voice):
    with pytest.raises(ValueError, match="voice"):
        KyutaiMLXTTSEngine(voice=voice)


@pytest.mark.parametrize(
    ("system", "machine", "expected"),
    [
        ("Darwin", "arm64", "kyutai"),
        ("Darwin", "x86_64", "phonon"),
        ("Linux", "arm64", "phonon"),
    ],
)
def test_platform_default(monkeypatch, system, machine, expected):
    monkeypatch.setattr("platform.system", lambda: system)
    monkeypatch.setattr("platform.machine", lambda: machine)
    assert default_tts_backend() == expected


def test_kyutai_audited_voice_and_codebook_selection_and_rejects_removed_backends():
    assert create_tts_engine("kyutai").voice == "vctk/p333_023.wav"
    assert create_tts_engine("kyutai", kyutai_codebooks=16).n_q == 16
    with pytest.raises(ValueError):
        create_tts_engine("kyutai", kyutai_codebooks=12)
    for removed in ("qwen", "pocket", "kokoro", "vibevoice"):
        with pytest.raises(ValueError, match="Unsupported TTS backend"):
            create_tts_engine(removed)
    assert len(KyutaiMLXTTSEngine.PREDEFINED_VOICES) == 8
    assert all(v.startswith(("vctk/", "voice-donations/")) for v in KyutaiMLXTTSEngine.PREDEFINED_VOICES)


def test_unheard_committed_seconds_conserves_word_budget_across_render_and_playback():
    rendered = threading.Event()
    proceed = threading.Event()

    class PacedWordVoice:
        sample_rate = 24000
        speed = 1.0

        def stream_turn(self, words, stop):
            first = words.get()
            if first is None:
                return
            yield np.ones(2400, dtype=np.float32) * 0.2, first
            if first == "order":
                rendered.set()
                proceed.wait(2.0)
            while (w := words.get()) is not None:
                yield np.ones(2400, dtype=np.float32) * 0.2, w

    audio = FullDuplexAudioEngine(tts_engine=PacedWordVoice(), use_aec=False, max_prebuffer_s=None)
    audio._tts_thread = threading.Thread(target=audio._tts_worker, daemon=True)
    audio._tts_thread.start()
    try:
        audio.enqueue_word("order")
        audio.enqueue_word("ceramic")
        est_order = estimate_word_duration_s("order", speed=1.0)
        est_ceramic = estimate_word_duration_s("ceramic", speed=1.0)
        assert rendered.wait(2.0)
        # "order" rendered 0.10 s into ring, leaving (est_order - 0.10) active + est_ceramic pending.
        # Total unheard must match est_order + est_ceramic without double-counting the 0.10 s in ring!
        assert audio.buffered_seconds == pytest.approx(0.10, abs=1e-4)
        assert audio.unheard_committed_seconds == pytest.approx(est_order + est_ceramic, abs=0.02)

        # Play out the 0.10 s ring into the DAC: ring drains to 0, while the 0.10 s stays in DAC until played!
        audio._output_callback(np.zeros((2400, 1), dtype=np.float32), 2400, None, SimpleNamespace(output_underflow=False))
        assert audio.active_words == ["order"]
        assert audio.buffered_seconds == 0.0
        assert audio.unheard_committed_seconds == pytest.approx(est_order + est_ceramic, abs=0.03)
        # Once 0.10 s of wall time elapses (DAC finishes), unheard_committed_seconds drops by 0.10 s.
        time.sleep(0.11)
        assert audio.unheard_committed_seconds == pytest.approx(est_order - 0.10 + est_ceramic, abs=0.03)

        proceed.set()
        audio.end_speech_turn()
        # Start a second turn right behind the first; first turn cleanup must not erase second turn's budget.
        audio.enqueue_word("lamp")
        audio.end_speech_turn()
        deadline = time.monotonic() + 2.0
        while audio.buffered_seconds < 0.19 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert audio.buffered_seconds == pytest.approx(0.20, abs=1e-4)
        assert audio.unheard_committed_seconds == pytest.approx(0.20, abs=0.02)
    finally:
        proceed.set()
        audio.stop()
