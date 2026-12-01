from unittest.mock import Mock, create_autospec

import numpy as np
import pytest

import duplex_voice_loop as loop
import streaming_asr
from audio_io import FullDuplexAudioEngine
from tools import build_default_tools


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
