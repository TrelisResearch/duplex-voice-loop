from threading import Event, Thread
from types import SimpleNamespace

import numpy as np
import pytest

from audio_io import FullDuplexAudioEngine


class FixtureVoice:
    sample_rate = 24000
    speed = 1.0

    def __init__(self):
        self.done = Event()
        self.frames = 24 * 300

    def stream_chunks(self, text, *, stop_event):
        self.done.clear()
        yield from np.array_split(np.full(self.frames, 0.5, dtype=np.float32), 6)
        self.done.set()


@pytest.fixture
def playback():
    voice = FixtureVoice()
    audio = FullDuplexAudioEngine(tts_engine=voice, use_aec=False, max_prebuffer_s=None)
    audio._tts_thread = Thread(target=audio._tts_worker, daemon=True)
    audio._tts_thread.start()
    try:
        yield audio, voice
    finally:
        audio.stop()


def enqueue(playback, text):
    audio, voice = playback
    voice.done.clear()
    audio.enqueue_speech(text)
    assert voice.done.wait(2)


def render(audio, ms=10):
    buf = np.zeros((ms * 24, 1), dtype=np.float32)
    audio._output_callback(buf, len(buf), None, SimpleNamespace(output_underflow=False))
    return buf[:, 0]


def test_committed_clauses_play_through_and_track_active_echo_words(playback):
    audio, _ = playback
    enqueue(playback, "I found your order.")
    enqueue(playback, "The lamp arrived yesterday.")
    assert audio.buffered_seconds == pytest.approx(0.60, abs=1e-4)
    assert audio.unheard_committed_seconds == pytest.approx(0.60, abs=1e-4)

    out1 = render(audio, 300)
    assert np.max(out1) == 0.5
    assert "order" in audio.active_words
    assert "yesterday" not in audio.active_words
    assert audio.buffered_seconds == pytest.approx(0.30, abs=1e-4)

    out2 = render(audio, 300)
    assert np.max(out2) == 0.5
    assert "yesterday" in audio.active_words
    assert audio.buffered_seconds == 0.0
    assert not render(audio, 20).any()


def test_microphone_and_echo_reference_continue_through_playthrough(playback, monkeypatch):
    audio, _ = playback
    reverse_frames = []

    def process(frame, *, reverse):
        if reverse:
            reverse_frames.append(frame.copy())
        return frame

    audio._apm = object()
    monkeypatch.setattr(audio, "_process_apm_10ms", process)
    enqueue(playback, "I found your order.")
    mic = np.full((160, 1), 0.125, dtype=np.float32)
    for _ in range(32):
        render(audio, 10)
        audio._input_callback(mic, len(mic), None, None)
    assert all(frame.any() for frame in reverse_frames[:30])
    assert not reverse_frames[-1].any()
    np.testing.assert_array_equal(audio.drain_mic_16k(), np.tile(mic[:, 0], 32))


def test_stop_clears_buffers_and_exits_worker_cleanly(playback):
    audio, _ = playback
    enqueue(playback, "Here is your order.")
    assert audio.buffered_seconds > 0.0
    audio.stop()
    assert audio.buffered_seconds == 0.0
    assert audio.unheard_committed_seconds == 0.0
