from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import numpy as np
import pytest
import torch

import duplex_voice_loop as loop
import streaming_asr
from audio_io import FullDuplexAudioEngine
from tools import build_default_tools


@pytest.mark.parametrize(("system", "machine", "mps", "expected"), [
    ("Darwin", "arm64", True, "mps"),
    ("Darwin", "arm64", False, "cpu"),
    ("Linux", "aarch64", False, "cpu"),
])
def test_live_nemotron_uses_available_apple_gpu_by_default(monkeypatch, system, machine, mps, expected):
    monkeypatch.setattr(loop.platform, "system", lambda: system)
    monkeypatch.setattr(loop.platform, "machine", lambda: machine)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    parser = loop.build_arg_parser()
    assert parser.parse_args(["--tts", "kyutai", "--debug"]).asr_device == expected
    assert parser.parse_args(["--tts", "kyutai", "--asr-device", "cpu"]).asr_device == "cpu"


def replay_live(
    monkeypatch,
    caller,
    agent,
    ticks,
    *,
    word_streaming=False,
    backend="none",
    unheard_by_frame=None,
    max_committed_speech_s=1.50,
):
    frame = 0
    asr = Mock()
    asr.feed_audio.side_effect = ["warmup", *(caller.get(i, "") for i in range(ticks)), KeyboardInterrupt()]
    monkeypatch.setattr(streaming_asr, "load_streaming_asr", lambda *a, **kw: asr)

    class StubAudio:
        active_words = []
        output_underflows = 0
        aec_active = False
        buffered_seconds = 0.0

        @property
        def unheard_committed_seconds(self):
            return unheard_by_frame.get(frame, 0.0) if unheard_by_frame is not None else 0.0

        def start(self):
            pass

        def stop(self):
            pass

        def drain_mic_16k(self):
            return np.zeros(1280)

        def drain_speech_events(self):
            return iter(())

        def enqueue_speech(self, text):
            clauses.append((frame, text))

        def enqueue_word(self, word):
            clauses.append((frame, word))

        def end_speech_turn(self):
            clauses.append((frame, None))

        def update_sentence_deadline(self, ends_sentence):
            pass

    audio = StubAudio()
    model = Mock()
    steps = []
    pause_flags = []
    clauses = []

    def step(tokens, **kwargs):
        paused = bool(kwargs.get("pause_speech", False))
        steps.append(tokens)
        pause_flags.append(paused)
        text = agent.get(frame)
        if text and paused:
            return Mock(tool_calls=[], emitted_token=None, emitted_text="", speech_paused=True)
        return Mock(tool_calls=[], emitted_token=1 if text else None, emitted_text=text or "", speech_paused=False)

    def advance(delay):
        nonlocal frame
        frame += 1

    model.new_streamer.return_value.step.side_effect = step
    model.tokenizer.encode.side_effect = lambda text, **kw: list(text.encode())
    if word_streaming:
        if backend == "none":
            monkeypatch.setattr(loop, "create_tts_engine", lambda *a, **kw: SimpleNamespace(supports_word_streaming=True, voice="vctk/p333_023.wav"))
        audio.enqueue_speech = lambda _text: (_ for _ in ()).throw(AssertionError("Unexpected clause synthesis"))
    monkeypatch.setattr(loop, "FullDuplexAudioEngine", lambda **kw: audio)
    monkeypatch.setattr(loop, "time", SimpleNamespace(perf_counter=lambda: 1 + frame * 0.08, sleep=advance))
    loop.run_live_voice_loop(
        model,
        backend_label="replay",
        system_prompt="",
        registry=None,
        asr_backend="nemotron",
        asr_device="mps",
        asr_lookahead=0,
        tts_backend=backend,
        voice=None,
        use_aec=False,
        record_path=None,
        temperature=0,
        emit_bias=0,
        token=None,
        max_committed_speech_s=max_committed_speech_s,
    )
    return clauses, steps, pause_flags


def test_kyutai_starts_on_first_word_and_waits_for_cents(monkeypatch):
    agent = {0: "That costs $68.", 4: "50 plus tax."}
    spoken, _, _ = replay_live(monkeypatch, {}, agent, 12, backend="kyutai", word_streaming=True)
    assert spoken[:2] == [(0, "That"), (0, "costs")]
    assert [word for frame, word in spoken if frame == 4] == "sixty eight dollars fifty cents plus tax.".split()
    assert spoken[-1] == (8, None)


def test_word_tts_receives_completed_words_on_the_original_frame(monkeypatch):
    agent = {0: "Let me ch", 1: "eck", 3: " that.", 10: "Here we go. "}
    spoken, _, _ = replay_live(monkeypatch, {}, agent, 21, word_streaming=True)
    assert spoken == [
        (0, "Let"),
        (0, "me"),
        (3, "check"),
        (3, "that."),
        (7, None),
        (10, "Here"),
        (10, "we"),
        (10, "go."),
        (14, None),
    ]


def test_caller_speech_during_playback_plays_committed_speech_through_without_cancel(monkeypatch):
    # Caller interrupts while agent is speaking. App never cancels TTS or suppresses lowercase continuations;
    # Duplex receives caller tokens on every tick, yields naturally, and already-committed words finish.
    agent = {0: "I checked ", 1: "your order", 2: " for ", 6: "Sure, ", 7: "it was $68."}
    caller = {1: "Wait how much was it"}
    spoken, steps, _ = replay_live(monkeypatch, caller, agent, 16, word_streaming=True)
    assert bytes(steps[1]).decode() == "Wait how much was it"
    words = [text for _, text in spoken if text is not None]
    assert words == ["I", "checked", "your", "order", "for", "Sure,", "it", "was", "sixty", "eight", "dollars."]


def test_bounded_speech_window_pauses_commitments_while_keeping_clock_listening_and_turn_open(monkeypatch):
    # Frames 2..6 have unheard_committed_s above the 1.50 s cap -> pause_speech=True,
    # incoming caller text still reaches Duplex on frame 4, and the open Kyutai turn is NOT closed
    # during paused frames (silent_agent_streak does not fire on speech_paused=True).
    # At frame 7 unheard drops to 0.90 s (<= 1.00 s resume) -> resumes and finishes cleanly.
    unheard = {0: 0.0, 1: 0.8, 2: 1.55, 3: 1.40, 4: 1.25, 5: 1.15, 6: 1.05, 7: 0.90, 8: 0.60, 9: 0.30}
    agent = {
        0: "Your order ",
        1: "NW4821 ",
        2: "held_a ",
        3: "held_b ",
        4: "held_c ",
        5: "held_d ",
        6: "held_e ",
        7: "arrived.",
    }
    caller = {4: "actually check the price"}
    spoken, steps, pause_flags = replay_live(
        monkeypatch,
        caller,
        agent,
        15,
        word_streaming=True,
        unheard_by_frame=unheard,
        max_committed_speech_s=1.50,
    )
    assert pause_flags[:10] == [False, False, True, True, True, True, True, False, False, False]
    # Caller input on paused frame 4 still entered Duplex immediately.
    assert bytes(steps[4]).decode() == "actually check the price"
    # None of the held words were committed, and turn did not prematurely close during frames 2..6!
    assert (0, "Your") in spoken and (1, "N") in spoken
    assert all(not (isinstance(w, str) and w.startswith("held_")) for _, w in spoken)
    turn_ends = [f for f, w in spoken if w is None]
    assert turn_ends == [11]
    assert (7, "arrived.") in spoken


def test_last_caller_word_appears_before_the_next_turn(monkeypatch, capsys):
    caller = {0: " What's your", 2: " na", 3: "me", 55: " Okay."}
    _, steps, _ = replay_live(monkeypatch, caller, {12: "My name is Soul."}, 58)
    transcript = capsys.readouterr().out
    assert "You: What's your name" in transcript.split("Agent: My name is Soul.")[0]
    for frame, text in caller.items():
        assert steps[frame] == list(text.encode())


def test_story_overlap_keeps_one_spoken_phrase(monkeypatch):
    agent = {1: "Oh, that sounds", 13: " like", 20: " a", 29: " fun game."}
    caller = {frame: " still talking" for frame in range(0, 30, 4)}
    clauses, _, _ = replay_live(monkeypatch, caller, agent, 40)
    assert clauses == [(31, "Oh, that sounds like a fun game.")]


def test_order_digits_and_refund_visible_during_asr_silence(monkeypatch, capsys):
    caller = {0: "thirty three ten", 2: " five", 100: "no no a re", 102: "fund"}
    agent = {9: "Let me check.", 110: "I can explain your options."}
    _, steps, _ = replay_live(monkeypatch, caller, agent, 120)
    transcript = capsys.readouterr().out
    before_lookup, after_lookup = transcript.split("Agent: Let me check.")
    assert "You: thirty three ten five" in before_lookup
    assert "You: no no a refund" in after_lookup.split("Agent: I can explain")[0]
    assert bytes(steps[2]).decode() == " five"
    assert bytes(steps[100] + steps[102]).decode() == "no no a refund"


def test_unfinished_response_has_a_deadline_during_continuous_caller_speech(monkeypatch):
    caller = {frame: " speaking" for frame in range(0, 25, 3)}
    clauses, _, _ = replay_live(monkeypatch, caller, {1: "I think"}, 25)
    assert clauses == [(15, "I think")]


def test_quiet_caller_and_short_acknowledgment_keep_existing_latency(monkeypatch):
    clauses, _, _ = replay_live(monkeypatch, {22: " and then"}, {1: "Here we go", 23: "Mm-hmm."}, 35)
    assert clauses == [(8, "Here we go"), (23, "Mm-hmm.")]


def test_late_question_mark_stays_on_agent_line(monkeypatch, capsys):
    replay_live(monkeypatch, {}, {1: "A refund or a replacement", 35: "?"}, 40)
    transcript = capsys.readouterr().out
    assert "Agent: A refund or a replacement?" in transcript


def test_moonshine_loads_english_tiny_model(monkeypatch):
    moonshine = pytest.importorskip("moonshine_voice")
    resolve = create_autospec(moonshine.get_model_for_language, return_value=("model", moonshine.ModelArch.TINY))
    monkeypatch.setattr(moonshine, "get_model_for_language", resolve)
    transcriber = Mock()
    monkeypatch.setattr(moonshine, "Transcriber", transcriber)
    streaming_asr.load_streaming_asr("moonshine", language="en-US")
    resolve.assert_called_once_with("en", wanted_model_arch=moonshine.ModelArch.TINY)
    transcriber.return_value.start.assert_called_once()


def test_live_startup_warms_asr_before_opening_audio(monkeypatch, capsys):
    asr = Mock()
    asr.feed_audio.side_effect = ["discarded warmup text", " yes please", "", "", KeyboardInterrupt()]
    monkeypatch.setattr(streaming_asr, "load_streaming_asr", lambda *a, **kw: asr)
    audio = Mock(active_words=[], output_underflows=0, aec_active=False, unheard_committed_seconds=0.0, buffered_seconds=0.0)

    def check_before_open():
        asr.reset.assert_called_once()
        assert "Speak anytime" not in capsys.readouterr().out

    audio.start.side_effect = check_before_open
    audio.drain_mic_16k.return_value = np.zeros(1280)
    monkeypatch.setattr(loop, "FullDuplexAudioEngine", lambda **kw: audio)
    monkeypatch.setattr(loop.time, "sleep", lambda delay: None)
    model = Mock()
    model.tokenizer.encode.return_value = [1]
    model.new_streamer.return_value.step.side_effect = [
        Mock(tool_calls=[], emitted_token=None, emitted_text="", speech_paused=False),
        Mock(tool_calls=[], emitted_token=2, emitted_text="I can ", speech_paused=False),
        Mock(tool_calls=[], emitted_token=2, emitted_text="help.", speech_paused=False),
    ]
    loop.run_live_voice_loop(
        model,
        backend_label="test",
        system_prompt="",
        registry=build_default_tools(),
        asr_backend="nemotron",
        asr_device="cpu",
        asr_lookahead=3,
        tts_backend="none",
        voice=None,
        use_aec=False,
        record_path=None,
        temperature=0,
        emit_bias=0,
        token=None,
    )
    transcript = capsys.readouterr().out
    assert "Speak anytime" in transcript
    asr.reset.assert_called_once()
    assert "discarded warmup text" not in transcript
    assert transcript.split("[stop]")[1].count("You:") == 0
    assert "Agent: I can help." in transcript


def test_output_underflows_count_device_reports():
    audio = FullDuplexAudioEngine(use_aec=False)
    for underflow in (False, True, False, True):
        audio._output_callback(np.zeros((240, 1)), 240, None, Mock(output_underflow=underflow))
    assert audio.output_underflows == 2


def test_needs_text_lookahead_prevents_two_word_starvation():
    tts = Mock(sample_rate=24000, speed=1.0)
    audio = FullDuplexAudioEngine(tts_engine=tts, use_aec=False)
    assert audio.needs_text_lookahead is False
    audio.enqueue_word("congratulations")
    audio.enqueue_word("automatically")
    assert audio.unheard_committed_seconds >= 1.50
    # Two lookahead words with empty PCM ring must request more text instead of pausing Duplex.
    assert audio.needs_text_lookahead is True
    # Adding a third word allows Kyutai to synthesize freely without needing more lookahead.
    audio.enqueue_word("today")
    assert audio.needs_text_lookahead is False


def test_offline_tools_respect_requested_temperature(monkeypatch):
    model = Mock()
    step = model.new_streamer.return_value.step
    step.return_value = Mock(tool_calls=[], emitted_token=None)
    monkeypatch.setattr(loop, "pace_text_to_frames", lambda *args, **kwargs: ({}, 0))
    loop.run_text_test(
        model,
        backend_label="test",
        system_prompt="",
        prompt_text="order NW4821",
        registry=build_default_tools(),
        temperature=0.25,
        emit_bias=0,
        max_seconds=0.08,
    )
    assert step.call_args.kwargs["temperature"] == 0.25
