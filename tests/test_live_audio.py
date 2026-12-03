from types import SimpleNamespace
from unittest.mock import Mock, create_autospec, patch

import numpy as np
import pytest
import torch

import duplex_voice_loop as loop
import streaming_asr
from nemotron_stream_asr import NemotronStreamSession
from tools import build_default_tools


@pytest.mark.parametrize(
    ("system", "machine", "mps", "expected"),
    [
        ("Darwin", "arm64", True, "mps"),
        ("Darwin", "arm64", False, "cpu"),
        ("Linux", "aarch64", False, "cpu"),
    ],
)
def test_live_nemotron_uses_available_apple_gpu_by_default(monkeypatch, system, machine, mps, expected):
    monkeypatch.setattr(loop.platform, "system", lambda: system)
    monkeypatch.setattr(loop.platform, "machine", lambda: machine)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    parser = loop.build_arg_parser()
    assert parser.parse_args(["--debug"]).asr_device == expected
    assert parser.parse_args(["--asr-device", "cpu"]).asr_device == "cpu"


def replay_live(monkeypatch, caller, agent, ticks):
    frame = 0
    asr = Mock()
    asr.feed_audio.side_effect = ["warmup", *(caller.get(i, "") for i in range(ticks)), KeyboardInterrupt()]
    monkeypatch.setattr(streaming_asr, "load_streaming_asr", lambda *a, **kw: asr)

    class StubMic:
        def start(self):
            pass

        def stop(self):
            pass

        def drain_mic_16k(self):
            return np.zeros(1280, dtype=np.float32)

    mic = StubMic()
    model = Mock()
    steps = []

    def step(tokens, **kwargs):
        steps.append(tokens)
        text = agent.get(frame)
        return Mock(tool_calls=[], emitted_token=1 if text else None, emitted_text=text or "")

    def advance(delay):
        nonlocal frame
        frame += 1

    model.new_streamer.return_value.step.side_effect = step
    model.tokenizer.encode.side_effect = lambda text, **kw: list(text.encode())
    monkeypatch.setattr(loop, "MicCapture", lambda **kw: mic)
    monkeypatch.setattr(loop, "time", SimpleNamespace(perf_counter=lambda: 1 + frame * 0.08, sleep=advance))
    loop.run_live_voice_loop(
        model,
        backend_label="replay",
        system_prompt="",
        registry=None,
        asr_backend="nemotron",
        asr_device="mps",
        asr_lookahead=0,
        record_path=None,
        temperature=0,
        emit_bias=0,
        token=None,
    )
    return steps


def test_last_caller_word_appears_before_the_next_turn(monkeypatch, capsys):
    caller = {0: " What's your", 2: " na", 3: "me", 55: " Okay."}
    steps = replay_live(monkeypatch, caller, {12: "My name is Soul."}, 58)
    transcript = capsys.readouterr().out
    assert "You: What's your name" in transcript.split("Agent: My name is Soul.")[0]
    for frame, text in caller.items():
        assert steps[frame] == list(text.encode())


def test_order_digits_and_refund_visible_during_asr_silence(monkeypatch, capsys):
    caller = {0: "thirty three ten", 2: " five", 100: "no no a re", 102: "fund"}
    agent = {9: "Let me check.", 110: "I can explain your options."}
    steps = replay_live(monkeypatch, caller, agent, 120)
    transcript = capsys.readouterr().out
    before_lookup, after_lookup = transcript.split("Agent: Let me check.")
    assert "You: thirty three ten five" in before_lookup
    assert "You: no no a refund" in after_lookup.split("Agent: I can explain")[0]
    assert bytes(steps[2]).decode() == " five"
    assert bytes(steps[100] + steps[102]).decode() == "no no a refund"


def test_late_question_mark_stays_on_agent_line(monkeypatch, capsys):
    replay_live(monkeypatch, {}, {1: "A refund or a replacement", 35: "?"}, 40)
    transcript = capsys.readouterr().out
    assert "Agent: A refund or a replacement?" in transcript


def test_caller_interruption_tokens_reach_model_immediately(monkeypatch, capsys):
    agent = {0: "I checked ", 1: "your order", 6: "Sure, it was $68."}
    caller = {1: "Wait how much was it?"}
    steps = replay_live(monkeypatch, caller, agent, 12)
    assert bytes(steps[1]).decode() == "Wait how much was it?"
    transcript = capsys.readouterr().out
    assert "Wait how much was it?" in transcript
    assert "Sure, it was $68." in transcript


def test_moonshine_loads_english_tiny_model(monkeypatch):
    moonshine = pytest.importorskip("moonshine_voice")
    resolve = create_autospec(moonshine.get_model_for_language, return_value=("model", moonshine.ModelArch.TINY))
    monkeypatch.setattr(moonshine, "get_model_for_language", resolve)
    transcriber = Mock()
    monkeypatch.setattr(moonshine, "Transcriber", transcriber)
    streaming_asr.load_streaming_asr("moonshine", language="en-US")
    resolve.assert_called_once_with("en", wanted_model_arch=moonshine.ModelArch.TINY)
    transcriber.return_value.start.assert_called_once()


def test_moonshine_normalizes_regional_language_tag():
    fake_moonshine = SimpleNamespace(
        ModelArch=SimpleNamespace(TINY="tiny"),
        Transcriber=Mock(),
        TranscriptEventListener=object,
        get_model_for_language=Mock(return_value=("m", "tiny")),
    )
    with patch.dict("sys.modules", {"moonshine_voice": fake_moonshine}):
        streaming_asr.load_streaming_asr("moonshine", language="en-GB")
    fake_moonshine.get_model_for_language.assert_called_once_with("en", wanted_model_arch="tiny")


def test_nemotron_stft_slice_padded_and_chunk_geometry_handles_all_lookaheads() -> None:
    buf = np.arange(1, 21, dtype=np.float32)
    np.testing.assert_array_equal(
        NemotronStreamSession._slice_padded(buf, -3, 6), np.array([0, 0, 0, 1, 2, 3], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        NemotronStreamSession._slice_padded(buf, 18, 5), np.array([19, 20, 0, 0, 0], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        NemotronStreamSession._slice_padded(buf, 4, 4), np.array([5, 6, 7, 8], dtype=np.float32)
    )


def test_live_startup_warms_asr_before_opening_microphone(monkeypatch, capsys):
    asr = Mock()
    asr.feed_audio.side_effect = ["discarded warmup text", " yes please", "", "", KeyboardInterrupt()]
    monkeypatch.setattr(streaming_asr, "load_streaming_asr", lambda *a, **kw: asr)
    mic = Mock()

    def check_before_open():
        asr.reset.assert_called_once()
        assert "Speak anytime" not in capsys.readouterr().out

    mic.start.side_effect = check_before_open
    mic.drain_mic_16k.return_value = np.zeros(1280, dtype=np.float32)
    monkeypatch.setattr(loop, "MicCapture", lambda **kw: mic)
    monkeypatch.setattr(loop.time, "sleep", lambda delay: None)
    model = Mock()
    model.tokenizer.encode.return_value = [1]
    model.new_streamer.return_value.step.side_effect = [
        Mock(tool_calls=[], emitted_token=None, emitted_text=""),
        Mock(tool_calls=[], emitted_token=2, emitted_text="I can "),
        Mock(tool_calls=[], emitted_token=2, emitted_text="help."),
    ]
    loop.run_live_voice_loop(
        model,
        backend_label="test",
        system_prompt="",
        registry=build_default_tools(),
        asr_backend="nemotron",
        asr_device="cpu",
        asr_lookahead=3,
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
