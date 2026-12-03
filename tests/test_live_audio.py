from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import numpy as np
import pytest
import torch

import duplex_voice_loop as loop
import streaming_asr
from audio_io import FullDuplexAudioEngine
from tools import build_default_tools


@pytest.mark.parametrize("speaker", ["qwen", "kyutai"])
@pytest.mark.parametrize(("system", "machine", "mps", "expected"), [
    ("Darwin", "arm64", True, "mps"),
    ("Darwin", "arm64", False, "cpu"),
    ("Linux", "aarch64", False, "cpu"),
])
def test_live_nemotron_uses_available_apple_gpu_by_default(monkeypatch, speaker, system, machine, mps, expected):
    monkeypatch.setattr(loop.platform, "system", lambda: system)
    monkeypatch.setattr(loop.platform, "machine", lambda: machine)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    parser = loop.build_arg_parser()
    assert parser.parse_args(["--tts", speaker, "--debug"]).asr_device == expected
    assert parser.parse_args(["--tts", speaker, "--asr-device", "cpu"]).asr_device == "cpu"


def replay_live(monkeypatch, caller, agent, ticks, *, word_streaming=False, playing=False, backend="none"):
    frame = 0
    asr = Mock()
    asr.feed_audio.side_effect = ["warmup", *(caller.get(i, "") for i in range(ticks)), KeyboardInterrupt()]
    monkeypatch.setattr(streaming_asr, "load_streaming_asr", lambda *a, **kw: asr)
    audio = Mock(is_speaking_non_backchannel=False, active_words=[], output_underflows=0, aec_active=False)
    audio.drain_mic_16k.return_value = np.zeros(1280)
    model = Mock()
    steps = []
    clauses = []

    def step(tokens, **kwargs):
        steps.append(tokens)
        text = agent.get(frame)
        return Mock(tool_calls=[], emitted_token=1 if text else None, emitted_text=text)

    def advance(delay):
        nonlocal frame
        frame += 1

    model.new_streamer.return_value.step.side_effect = step
    model.tokenizer.encode.side_effect = lambda text, **kw: list(text.encode())
    audio.enqueue_speech.side_effect = lambda text: clauses.append((frame, text))
    if word_streaming:
        audio.is_playing = playing
        audio.cancel.side_effect = lambda: clauses.append((frame, "CANCEL")) or True
        audio.current_turn_played_s = 0.6
        if backend == "none":
            monkeypatch.setattr(loop, "create_tts_engine", lambda *a, **kw: SimpleNamespace(supports_word_streaming=True))
        audio.enqueue_speech.side_effect = AssertionError("Unexpected clause synthesis")
        audio.enqueue_word.side_effect = lambda word: clauses.append((frame, word))
        audio.end_speech_turn.side_effect = lambda: clauses.append((frame, None))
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
    )
    return clauses, steps


def test_qwen_starts_on_first_word_and_waits_for_cents(monkeypatch):
    agent = {0: "That costs $68.", 4: "50 plus tax."}
    spoken, _ = replay_live(monkeypatch, {}, agent, 12, backend="qwen", word_streaming=True)
    assert spoken[:2] == [(0, "That"), (0, "costs")]
    assert [word for frame, word in spoken if frame == 4] == "sixty eight dollars fifty cents plus tax.".split()
    assert spoken[-1] == (8, None)


def test_word_tts_receives_completed_words_on_the_original_frame(monkeypatch):
    agent = {0: "Let me ch", 1: "eck", 3: " that.", 10: "Here we go. "}
    spoken, _ = replay_live(monkeypatch, {}, agent, 21, word_streaming=True)
    assert spoken == [(0, "Let"), (0, "me"), (3, "check"), (3, "that."), (7, None),
                      (10, "Here"), (10, "we"), (10, "go."), (14, None)]


@pytest.mark.parametrize("interrupt", ["stop", "wait", "hold on", "different"])
def test_barge_in_after_model_pause_discards_only_stale_continuation(monkeypatch, interrupt):
    agent = {0: "Yesterday.", 3: " calling", 4: ",", 5: " for", 6: "Sure,", 7: " I can help."}
    spoken, _ = replay_live(monkeypatch, {3: interrupt}, agent, 16, word_streaming=True, playing=True)
    assert (3, "CANCEL") in spoken
    words = [text for _, text in spoken if text not in (None, "CANCEL")]
    assert words == ["Yesterday.", "Sure,", "I", "can", "help."]


def test_last_caller_word_appears_before_the_next_turn(monkeypatch, capsys):
    caller = {0: " What's your", 2: " na", 3: "me", 55: " Okay."}
    _, steps = replay_live(monkeypatch, caller, {12: "My name is Soul."}, 58)
    transcript = capsys.readouterr().out
    assert "You: What's your name" in transcript.split("Agent: My name is Soul.")[0]
    for frame, text in caller.items():
        assert steps[frame] == list(text.encode())


def test_story_overlap_keeps_one_spoken_phrase(monkeypatch):
    agent = {1: "Oh, that sounds", 13: " like", 20: " a", 29: " fun game."}
    caller = {frame: " still talking" for frame in range(0, 30, 4)}
    clauses, _ = replay_live(monkeypatch, caller, agent, 40)
    assert clauses == [(31, "Oh, that sounds like a fun game.")]


def test_order_digits_and_refund_visible_during_asr_silence(monkeypatch, capsys):
    caller = {0: "thirty three ten", 2: " five", 100: "no no a re", 102: "fund"}
    agent = {9: "Let me check.", 110: "I can explain your options."}
    _, steps = replay_live(monkeypatch, caller, agent, 120)
    transcript = capsys.readouterr().out
    before_lookup, after_lookup = transcript.split("Agent: Let me check.")
    assert "You: thirty three ten five" in before_lookup
    assert "You: no no a refund" in after_lookup.split("Agent: I can explain")[0]
    assert bytes(steps[2]).decode() == " five"
    assert bytes(steps[100] + steps[102]).decode() == "no no a refund"


def test_unfinished_response_has_a_deadline_during_continuous_caller_speech(monkeypatch):
    caller = {frame: " speaking" for frame in range(0, 25, 3)}
    clauses, _ = replay_live(monkeypatch, caller, {1: "I think"}, 25)
    assert clauses == [(15, "I think")]


def test_quiet_caller_and_short_acknowledgment_keep_existing_latency(monkeypatch):
    clauses, _ = replay_live(monkeypatch, {22: " and then"}, {1: "Here we go", 23: "Mm-hmm."}, 35)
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


@pytest.mark.parametrize(("pieces", "interrupts"), [((" ce", "ram", "ic."), 0), ((" yes", " please"), 1)])
def test_live_barge_in_counts_words(monkeypatch, capsys, pieces, interrupts):
    asr = Mock()
    asr.feed_audio.side_effect = ["discarded warmup text", *pieces, KeyboardInterrupt()]
    monkeypatch.setattr(streaming_asr, "load_streaming_asr", lambda *a, **kw: asr)
    audio = Mock(is_speaking_non_backchannel=True, seconds_since_playback=0, active_words=[], current_turn_played_s=1)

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
        Mock(tool_calls=[], emitted_token=2, emitted_text=piece)
        for piece in ((" order", "I can help.") if interrupts else (" Th", "anks.", ""))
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
    assert audio.interrupt.call_count == interrupts
    assert audio.note_caller_speech.call_count == len(pieces)
    if interrupts:
        audio.interrupt.assert_called_once_with(grace_ms=150)
    transcript = capsys.readouterr().out
    assert "Speak anytime" in transcript
    asr.reset.assert_called_once()
    assert "discarded warmup text" not in transcript
    assert transcript.split("[stop]")[1].count("You:") == 0
    if interrupts:
        assert "orderI" not in transcript
        assert "Agent: I can help." in transcript
    if not interrupts:
        assert "Thanks." in transcript
        assert "ceramic." in transcript
        assert "[Barge-In]" not in transcript


def test_output_underflows_count_device_reports():
    audio = FullDuplexAudioEngine(use_aec=False)
    for underflow in (False, True, False, True):
        audio._output_callback(np.zeros((240, 1)), 240, None, Mock(output_underflow=underflow))
    assert audio.output_underflows == 2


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
