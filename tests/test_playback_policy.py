from threading import Event, Thread
from types import SimpleNamespace

import numpy as np
import pytest

from audio_io import FullDuplexAudioEngine


class FixtureVoice:
    sample_rate = 24000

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
    audio = FullDuplexAudioEngine(tts_engine=voice, use_aec=False)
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


@pytest.mark.parametrize(
    ("text", "age", "protected"),
    [
        ("I hear you.", 0.4, True),
        ("I see what you mean.", 0.2, True),
        ("I hear you.", 0.6, False),
        ("I hear you, but your order is late.", 0.1, False),
        ("It costs twelve dollars.", 0.1, False),
        ("Mm-hmm.", 2.0, True),
    ],
)
def test_classifies_when_clause_reaches_speaker(playback, monkeypatch, text, age, protected):
    audio, _ = playback
    monkeypatch.setattr("audio_io.time.perf_counter", lambda: 10.0)
    enqueue(playback, text)
    audio.note_caller_speech(10.0 - age)
    render(audio)
    assert audio.is_speaking_non_backchannel is not protected
    audio.note_caller_speech(10.0)
    render(audio)
    assert audio.is_speaking_non_backchannel is not protected


def test_protection_ends_at_the_audible_clause_boundary(playback, monkeypatch):
    audio, _ = playback
    monkeypatch.setattr("audio_io.time.perf_counter", lambda: 1.2)
    audio.note_caller_speech(1.0)
    enqueue(playback, "I hear you.")
    enqueue(playback, "The order arrived yesterday.")
    render(audio, 290)
    assert not audio.is_speaking_non_backchannel
    assert not audio.interrupt(grace_ms=150)
    render(audio, 20)
    assert audio.is_speaking_non_backchannel


def test_queued_answer_does_not_make_playing_backchannel_interruptible(playback):
    audio, _ = playback
    enqueue(playback, "Mm-hmm.")
    enqueue(playback, "The order arrived yesterday.")
    render(audio)
    assert not audio.is_speaking_non_backchannel


def test_queued_acknowledgment_does_not_protect_the_answer(playback):
    audio, _ = playback
    enqueue(playback, "This lamp costs twenty dollars.")
    enqueue(playback, "Mm-hmm.")
    render(audio)
    assert audio.interrupt(grace_ms=150)
    assert not audio.interrupt(grace_ms=150)
    assert np.max(render(audio, 100)) == 0.5
    audio.interrupt()
    assert not render(audio, 200).any()


def test_contiguous_clauses_share_turn_timer(playback, monkeypatch):
    audio, _ = playback
    clock = [10.0]
    monkeypatch.setattr("audio_io.time.perf_counter", lambda: clock[0])
    enqueue(playback, "I found your order.")
    enqueue(playback, "The lamp arrived yesterday.")
    render(audio, 300)
    clock[0] += 0.30
    render(audio)
    assert audio.current_turn_played_s == pytest.approx(0.30)


def test_late_synthesis_cannot_restart_a_cancelled_answer(playback):
    audio, voice = playback
    waiting, release = Event(), Event()
    original = voice.stream_chunks

    def stalled(text, *, stop_event):
        if text == "New answer.":
            yield from original(text, stop_event=stop_event)
            return
        yield np.full(2400, 0.25, dtype=np.float32)
        waiting.set()
        assert release.wait(2)
        yield np.ones(2400, dtype=np.float32)

    voice.stream_chunks = stalled
    audio.enqueue_speech("Old answer.")
    try:
        assert waiting.wait(2)
        render(audio)
        assert audio.interrupt(grace_ms=150)
        audio.enqueue_speech("New answer.")
    finally:
        release.set()
    assert voice.done.wait(2)
    assert np.max(render(audio, 90)) == 0.25
    assert np.max(render(audio, 300)) == 0.5
    assert not render(audio).any()


def test_microphone_and_echo_reference_continue_through_cutoff(playback, monkeypatch):
    audio, _ = playback
    reverse_frames = []

    def process(frame, *, reverse):
        if reverse:
            reverse_frames.append(frame.copy())
        return frame

    audio._apm = object()
    monkeypatch.setattr(audio, "_process_apm_10ms", process)
    enqueue(playback, "I found your order.")
    render(audio)
    assert audio.interrupt(grace_ms=150)
    mic = np.full((160, 1), 0.125, dtype=np.float32)
    for _ in range(16):
        render(audio)
        audio._input_callback(mic, len(mic), None, None)
    assert all(frame.any() for frame in reverse_frames[:-1])
    assert not reverse_frames[-1].any()
    np.testing.assert_array_equal(audio.drain_mic_16k(), np.tile(mic[:, 0], 16))


@pytest.mark.parametrize(("already_played_ms", "remaining_ms"), [(10, 150), (280, 20)])
def test_grace_preserves_only_existing_current_clause(playback, already_played_ms, remaining_ms):
    audio, _ = playback
    enqueue(playback, "Here is your order.")
    enqueue(playback, "This queued sentence must be discarded.")
    render(audio, already_played_ms)
    assert audio.interrupt(grace_ms=150)
    assert not audio.is_speaking_non_backchannel
    tail = render(audio, 300)
    assert tail[remaining_ms * 24 - 2] > 0
    assert np.all(tail[remaining_ms * 24 - 1 :] == 0)
    assert np.max(tail) == 0.5
    assert "discarded" not in audio.active_words
    enqueue(playback, "Here is the new answer.")
    assert np.max(render(audio)) == 0.5
    audio.interrupt()
    assert not render(audio).any()
