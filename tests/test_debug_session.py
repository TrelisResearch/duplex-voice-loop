import json
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf

import duplex_voice_loop as loop
from audio_io import FullDuplexAudioEngine


def test_debug_session_saves_transcript_error_output_audio_and_timing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["duplex_voice_loop.py", "--debug", "--tts", "kyutai"])
    monkeypatch.setattr(loop, "_load_duplex_backend", lambda *a, **kw: (Mock(), "test"))

    def run(model, **kwargs):
        assert kwargs["tts_speed"] == 1.15
        print("Test transcript")
        print("Test diagnostic", file=sys.stderr)
        audio = FullDuplexAudioEngine(record_path=kwargs["record_path"], use_aec=False)
        audio._rec_mic.append(np.ones(160, dtype=np.float32) * 0.1)
        audio._rec_spk.append(np.ones(160, dtype=np.float32) * 0.2)
        audio.stop()
        kwargs["timing_log_path"].write_text('{"event":"ui_display"}\n')

    monkeypatch.setattr(loop, "run_live_voice_loop", run)
    for _ in range(2):
        loop.main()
    dirs = list((tmp_path / "debug_sessions").iterdir())
    assert len(dirs) == 2
    for folder in dirs:
        log = (folder / "session.log").read_text()
        assert "Test transcript" in log and "Test diagnostic" in log and "1.15" in log
        pcm, rate = sf.read(folder / "call.wav")
        assert rate == 16000 and pcm.shape == (160, 2)
        assert json.loads((folder / "timing.jsonl").read_text())["event"] == "ui_display"
    assert "Test transcript" in capsys.readouterr().out


def test_debug_captures_startup_failure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["duplex_voice_loop.py", "--debug"])
    monkeypatch.setattr(loop, "_load_duplex_backend", Mock(side_effect=RuntimeError("test model load error")))
    with pytest.raises(RuntimeError, match="test model load error"):
        loop.main()
    assert "RuntimeError: test model load error" in next(tmp_path.rglob("session.log")).read_text()
