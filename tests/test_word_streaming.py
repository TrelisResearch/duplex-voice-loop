import queue
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from audio_io import FullDuplexAudioEngine, KyutaiMLXTTSEngine, WordStreamBuffer, default_tts_backend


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


def test_scheduled_device_audio_remains_interruptible_after_ring_drains(monkeypatch):
    audio = FullDuplexAudioEngine(use_aec=False)
    monkeypatch.setattr("audio_io.time.perf_counter", lambda: 10.0)
    audio._out_ring.append((np.ones(240), "Yesterday"))
    audio._out_buffered_samples = 240
    timing = SimpleNamespace(currentTime=1.0, outputBufferDacTime=1.05)
    audio._output_callback(np.zeros((240, 1)), 240, timing, SimpleNamespace(output_underflow=False))
    assert not audio.is_speaking and audio.is_playing
    monkeypatch.setattr("audio_io.time.perf_counter", lambda: 10.07)
    assert not audio.is_playing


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


def test_kyutai_audited_voice_and_codebook_selection():
    from audio_io import create_tts_engine

    assert create_tts_engine("kyutai").voice == "vctk/p333_023.wav"
    assert create_tts_engine("kyutai", kyutai_codebooks=16).n_q == 16
    with pytest.raises(ValueError):
        create_tts_engine("kyutai", kyutai_codebooks=12)
    assert len(KyutaiMLXTTSEngine.PREDEFINED_VOICES) == 8
    assert all(v.startswith(("vctk/", "voice-donations/")) for v in KyutaiMLXTTSEngine.PREDEFINED_VOICES)


def test_qwen_releases_stream_after_interruption():
    from audio_io import create_tts_engine

    stop = threading.Event()
    closed = threading.Event()
    engine = create_tts_engine("qwen", speed=1)

    def generate(first, words, stop_event, speaker):
        assert speaker == "Aiden"
        try:
            while True:
                yield np.ones(240, dtype=np.float32), first
        finally:
            closed.set()

    engine._model = SimpleNamespace(stream_words=generate)
    chunks = engine.stream_chunks("Hello.", stop_event=stop)
    assert next(chunks).size == 240
    stop.set()
    assert list(chunks) == [] and closed.is_set()


def test_cancel_wakes_worker_discards_stale_pcm_and_preserves_next_turn():
    seen = queue.Queue()

    class Voice:
        sample_rate = 24000

        def stream_turn(self, words, stop):
            while (word := words.get()) is not None:
                yield np.ones(240, dtype=np.float32), word
                seen.put(word)
            if stop.is_set():  # Late delivery from an already running synthesis step.
                yield np.ones(240, dtype=np.float32), "stale"

    audio = FullDuplexAudioEngine(tts_engine=Voice(), use_aec=False)
    audio._tts_thread = threading.Thread(target=audio._tts_worker, daemon=True)
    audio._tts_thread.start()
    try:
        audio.enqueue_word("old")
        assert seen.get(timeout=2) == "old"
        audio.cancel()
        assert audio.buffered_seconds == 0
        audio.enqueue_word("new")
        audio.end_speech_turn()
        audio.enqueue_word("another")
        audio.end_speech_turn()
        assert [seen.get(timeout=2), seen.get(timeout=2)] == ["new", "another"]
        with audio._out_lock:
            assert [marker.word for _, marker in audio._out_ring] == ["new", "another"]
    finally:
        audio.stop()


def test_streaming_listening_phrase_is_protected_while_echo_tracks_only_audible_words():
    class Voice:
        sample_rate = 24000

        def stream_turn(self, words, stop):
            while (word := words.get()) is not None:
                yield np.ones(480, dtype=np.float32), word
            done.set()

    done = threading.Event()
    audio = FullDuplexAudioEngine(tts_engine=Voice(), use_aec=False)
    audio._tts_thread = threading.Thread(target=audio._tts_worker, daemon=True)
    audio._tts_thread.start()
    try:
        for word in "I hear you.".split():
            audio.enqueue_word(word)
        audio.end_speech_turn()
        assert done.wait(2)
        audio.note_caller_speech(time.perf_counter())
        audio._output_callback(np.zeros((240, 1)), 240, None, SimpleNamespace(output_underflow=False))
        assert audio.active_words == ["i"]
        assert not audio.is_speaking_non_backchannel
    finally:
        audio.stop()
