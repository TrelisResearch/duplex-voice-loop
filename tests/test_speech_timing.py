from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from audio_io import FullDuplexAudioEngine, SpeechClauseBuffer, is_likely_self_echo, norm_words


def _fake_sounddevice():
    return SimpleNamespace(InputStream=Mock(), OutputStream=Mock())


def test_speaker_echo_is_not_amplified_by_automatic_gain():
    with patch("livekit.rtc.AudioProcessingModule") as apm:
        FullDuplexAudioEngine()
    assert apm.call_args.kwargs["auto_gain_control"] is False


def test_echo_reference_changes_when_audio_reaches_output():
    audio = FullDuplexAudioEngine(tts_engine=Mock(sample_rate=24000), use_aec=False)
    audio.enqueue_speech("future words")
    assert not audio.active_words
    with audio._out_lock:
        audio._out_ring.append((np.ones(480), "spoken"))
        audio._out_buffered_samples = 480
    for _ in range(2):
        audio._output_callback(np.zeros((240, 1)), 240, None, Mock(output_underflow=False))
    assert audio.active_words == ["spoken"]


def test_aec_receives_portaudio_device_delay_before_capture():
    audio = FullDuplexAudioEngine(use_aec=False)
    audio._apm = Mock()
    fake_sd = _fake_sounddevice()
    fake_sd.InputStream.return_value.latency = 0.023
    fake_sd.OutputStream.return_value.latency = 0.045
    with patch.dict("sys.modules", {"sounddevice": fake_sd}):
        audio.start()
        audio._apm.set_stream_delay_ms.assert_called_once_with(68)
        audio.stop()


def test_identical_farewell_is_echo_even_after_recent_caller_speech():
    words = norm_words("You're welcome! Have a great day.")
    assert is_likely_self_echo("You’re welcome", words, caller_recently_spoke=True)
    assert not is_likely_self_echo("welcome home", words, caller_recently_spoke=True)


@pytest.mark.parametrize("recent", [True, False])
def test_split_echo_does_not_swallow_a_real_correction(recent):
    from audio_io import PlaybackEchoFilter

    guard = PlaybackEchoFilter()
    words = norm_words("You're welcome! Have a great day.")
    assert guard.feed(" You're", 1.0, words, recent) == ""
    assert guard.feed(" welcome", 1.3, words, recent) == ""
    assert guard.feed(" You're", 2.0, words, recent) == ""
    assert guard.feed(" mistaken", 2.2, words, recent) == " You're mistaken"
    assert guard.feed(" day", 3.0, words, True) == ""
    assert guard.feed("", 3.6, [], True) == " day"


def test_backchannel_and_long_stream_flush_on_real_token_boundaries():
    clauses = SpeechClauseBuffer(max_words=5)
    clauses.push("Oh no.")
    assert clauses.pop_ready() == "Oh no."
    for token in (" Let", " me", " finish", " quickly", " check", "ing"):
        clauses.push(token)
    clauses.push(" orders")
    assert clauses.pop_ready() == "Let me finish quickly checking"
    assert clauses.pop_ready(force=True) == "orders"


def test_streaming_tempo_preserves_pitch_and_flushes_tail():
    from audio_io import _tempo_chunks

    rate = 24000
    wav = np.sin(2 * np.pi * 220 * np.arange(rate) / rate).astype(np.float32)
    parts = np.array_split(wav, 24)
    source = iter(parts)
    output = _tempo_chunks(source, rate, 1.25)
    first = next(output)
    assert first.size and source.__length_hint__() > 0
    out = np.concatenate([first, *output])
    assert len(out) / rate == pytest.approx(0.8, abs=0.04)
    assert np.argmax(abs(np.fft.rfft(out))) * rate / len(out) == pytest.approx(220, abs=3)


def test_failed_tts_warmup_never_opens_microphone():
    tts = Mock(sample_rate=24000)
    tts.stream_chunks.side_effect = ValueError("synthesis failed")
    audio = FullDuplexAudioEngine(tts_engine=tts, use_aec=False)
    fake_sd = _fake_sounddevice()
    with patch.dict("sys.modules", {"sounddevice": fake_sd}):
        try:
            with pytest.raises(ValueError, match="synthesis failed"):
                audio.start()
            fake_sd.InputStream.assert_not_called()
        finally:
            audio.stop()


def test_silent_warmup_finishes_on_playback_worker_before_opening_devices():
    from threading import current_thread

    events = []

    def synthesize(text, **kwargs):
        events.append(current_thread())
        yield np.ones(512, dtype=np.float32)
        events.append("drained")

    tts = Mock(sample_rate=24000)
    tts.stream_chunks.side_effect = synthesize
    audio = FullDuplexAudioEngine(tts_engine=tts, use_aec=False)
    fake_sd = _fake_sounddevice()
    fake_sd.OutputStream.side_effect = lambda **kwargs: events.append("opened") or Mock()
    with patch.dict("sys.modules", {"sounddevice": fake_sd}):
        try:
            audio.start()
            assert events == [audio._tts_thread, "drained", "opened"]
            assert not audio.is_speaking and not audio.active_words
        finally:
            audio.stop()
