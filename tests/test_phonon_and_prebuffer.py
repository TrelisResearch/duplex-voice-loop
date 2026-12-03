"""Unit tests for PhononTTSEngine, Kokoro voices URL fix, bounded pre-buffer backpressure, and timing logs."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import audio_io
import duplex_voice_loop as loop
import streaming_asr


class _FakePhononStream:
    def __init__(self, chunks: list[np.ndarray]) -> None:
        self._chunks = chunks
        self.closed = False
        self.yielded = 0

    def __enter__(self) -> _FakePhononStream:
        return self

    def __exit__(self, *args: object) -> None:
        self.closed = True

    def close(self) -> None:
        self.closed = True

    def __iter__(self):
        for ch in self._chunks:
            if self.closed:
                return
            self.yielded += 1
            yield ch


def test_phonon_slices_large_chunks_caps_silence_and_cancels_cleanly() -> None:
    engine = audio_io.PhononTTSEngine.__new__(audio_io.PhononTTSEngine)
    engine.sample_rate = 24000
    engine.voice = "Hadley"
    engine.speed = 1.0
    engine.temperature = 0.15
    engine.quant = "q8_0"

    raw_chunks = [
        np.full(1920, 0.0001, dtype=np.float32),  # leading silence (skipped)
        np.full(1920, 0.05, dtype=np.float32),  # first voiced 80 ms
        np.full(13440, 0.08, dtype=np.float32),  # large 560 ms chunk -> sliced to 160 ms subchunks
        np.full(17280, 0.0001, dtype=np.float32),  # 720 ms trailing silence -> capped to 100 ms (2400 samples)
    ]
    fake_stream = _FakePhononStream(raw_chunks)
    engine._tts = Mock()
    engine._tts.stream.return_value = fake_stream

    out = list(engine.stream_chunks("I see your order NW4821.", subchunk_samples=3840))
    assert len(out) >= 4
    assert all(ch.size <= 3840 for ch in out)
    # Leading 1920 dropped, trailing 17280 capped to 2400 -> total 1920 + 13440 + 2400 = 17760 samples.
    assert sum(ch.size for ch in out) == 17760

    # Verify stop_event immediately closes underlying stream without requesting further chunks.
    stop_ev = threading.Event()
    fake_stream2 = _FakePhononStream(
        [np.full(7680, 0.06, dtype=np.float32) for _ in range(5)]
    )
    engine._tts.stream.return_value = fake_stream2
    gen = engine.stream_chunks("Long response.", stop_event=stop_ev, subchunk_samples=3840)
    first = next(gen)
    assert first.size == 3840
    stop_ev.set()
    assert list(gen) == []
    assert fake_stream2.closed is True
    assert fake_stream2.yielded == 1


def test_kokoro_downloads_voices_from_github_releases(tmp_path: Path, monkeypatch) -> None:
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"fake-onnx")
    seen_urls: list[str] = []

    def fake_urlretrieve(url: str, filename: Path | str):
        seen_urls.append(url)
        Path(filename).write_bytes(b"fake-voices")
        return (str(filename), None)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **kw: str(model_file))
    monkeypatch.setattr("urllib.request.urlretrieve", fake_urlretrieve)
    fake_kokoro_cls = Mock()
    with patch.dict("sys.modules", {"kokoro_onnx": SimpleNamespace(Kokoro=fake_kokoro_cls)}):
        audio_io.KokoroTTSEngine(cache_dir=tmp_path)

    assert seen_urls == [audio_io.KokoroTTSEngine.VOICES_URL]
    assert (tmp_path / "voices-v1.0.bin").exists()
    fake_kokoro_cls.assert_called_once_with(str(model_file), str(tmp_path / "voices-v1.0.bin"))


def test_bounded_prebuffer_pauses_tts_worker_and_reports_cut_seconds() -> None:
    emitted_count = 0
    third_chunk_reached = threading.Event()
    finished = threading.Event()

    class SlowDrainVoice:
        sample_rate = 24000

        def stream_chunks(self, text: str, *, stop_event: threading.Event | None = None):
            nonlocal emitted_count
            for idx in range(6):
                if stop_event is not None and stop_event.is_set():
                    return
                emitted_count = idx + 1
                if idx == 2:
                    third_chunk_reached.set()
                yield np.full(4800, 0.25, dtype=np.float32)  # 200 ms each -> 1.2 s total
            finished.set()

    audio = audio_io.FullDuplexAudioEngine(
        tts_engine=SlowDrainVoice(),
        use_aec=False,
        max_prebuffer_s=0.35,
    )
    audio._tts_thread = threading.Thread(target=audio._tts_worker, daemon=True)
    audio._tts_thread.start()
    try:
        audio.enqueue_speech("Here is your ceramic table lamp order.")
        assert third_chunk_reached.wait(2.0)
        time.sleep(0.08)
        # With 0.35 s cap (8400 samples) and 200 ms chunks (4800 samples), at most 2 chunks (400 ms)
        # can sit in the ring buffer before the worker blocks waiting for playback drain.
        assert not finished.is_set()
        assert audio.buffered_seconds <= 0.45

        # Play 10 ms so the clause becomes audible and interruptible, then interrupt with 150 ms grace.
        out = np.zeros((240, 1), dtype=np.float32)
        audio._output_callback(out, 240, None, SimpleNamespace(output_underflow=False))
        assert audio.is_speaking_non_backchannel
        assert audio.interrupt(grace_ms=150)
        # 400 ms buffered - 10 ms played - 150 ms grace = ~0.24 s discarded!
        assert 0.15 <= audio.last_interrupt_cut_s <= 0.30
    finally:
        audio.stop()


def test_timing_log_separates_asr_model_and_ui_timestamps(tmp_path: Path, monkeypatch) -> None:
    frame = 0
    asr = Mock()
    caller = {0: "thirty three ten", 2: " five"}
    asr.feed_audio.side_effect = ["warmup", *(caller.get(i, "") for i in range(12)), KeyboardInterrupt()]
    monkeypatch.setattr(streaming_asr, "load_streaming_asr", lambda *a, **kw: asr)

    audio = Mock(
        is_speaking_non_backchannel=False,
        active_words=[],
        output_underflows=0,
        aec_active=False,
        last_interrupt_cut_s=0.0,
    )
    audio.drain_mic_16k.return_value = np.zeros(1280)
    monkeypatch.setattr(loop, "FullDuplexAudioEngine", lambda **kw: audio)

    def advance(_delay: float) -> None:
        nonlocal frame
        frame += 1

    monkeypatch.setattr(loop, "time", SimpleNamespace(perf_counter=lambda: 1.0 + frame * 0.08, sleep=advance))

    model = Mock()
    model.tokenizer.encode.side_effect = lambda text, **kw: list(text.encode())
    model.new_streamer.return_value.step.return_value = Mock(tool_calls=[], emitted_token=None, emitted_text="")

    log_path = tmp_path / "timing.jsonl"
    loop.run_live_voice_loop(
        model,
        backend_label="test",
        system_prompt="",
        registry=None,
        asr_backend="nemotron",
        asr_device="cpu",
        asr_lookahead=0,
        tts_backend="none",
        voice=None,
        use_aec=False,
        record_path=None,
        temperature=0.0,
        emit_bias=0.0,
        token=None,
        timing_log_path=log_path,
    )

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    kinds = {ev["event"] for ev in events}
    assert kinds == {"asr_recognized", "model_received", "ui_display"}
    # "five" arrives at frame 2 for ASR/model, but _LiveTranscript holds the trailing word until idle flush at frame 6.
    asr_five = [ev for ev in events if ev["event"] == "asr_recognized" and "five" in ev["text"]][0]
    model_five = [ev for ev in events if ev["event"] == "model_received" and "five" in ev["text"]][0]
    ui_five = [ev for ev in events if ev["event"] == "ui_display" and "five" in ev["text"]][0]
    assert asr_five["frame"] == 2
    assert model_five["frame"] == 2
    assert ui_five["t_rel_s"] > model_five["t_rel_s"]


def test_cli_defaults_and_asr_language_and_agc_plumbing() -> None:
    args = loop.build_arg_parser().parse_args([])
    assert args.tts == audio_io.default_tts_backend()
    assert args.asr_lookahead == 3
    assert args.asr_language == "en-GB"
    assert args.agc is False

    args_custom = loop.build_arg_parser().parse_args(["--asr-language", "en-US", "--agc"])
    assert args_custom.asr_language == "en-US"
    assert args_custom.agc is True

    with patch("livekit.rtc.AudioProcessingModule") as apm:
        audio_io.FullDuplexAudioEngine(auto_gain_control=True)
    assert apm.call_args.kwargs["auto_gain_control"] is True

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
    from nemotron_stream_asr import NemotronStreamSession

    buf = np.arange(1, 21, dtype=np.float32)
    # Negative start (occurs at la=0 where 1*160 - 256 = -96) left-pads zeros cleanly.
    np.testing.assert_array_equal(NemotronStreamSession._slice_padded(buf, -3, 6), np.array([0, 0, 0, 1, 2, 3], dtype=np.float32))
    # Tail past end right-pads zeros cleanly.
    np.testing.assert_array_equal(NemotronStreamSession._slice_padded(buf, 18, 5), np.array([19, 20, 0, 0, 0], dtype=np.float32))
    # Interior slice matches exact view.
    np.testing.assert_array_equal(NemotronStreamSession._slice_padded(buf, 4, 4), np.array([5, 6, 7, 8], dtype=np.float32))

    # Verify exact n_fft//2 (256) offset formulas against real Nemotron feature extractor when cached.
    import pytest
    from transformers import AutoProcessor

    from nemotron_stream_asr import ASR_MODEL_ID

    try:
        proc = AutoProcessor.from_pretrained(ASR_MODEL_ID, local_files_only=True)
    except OSError:
        pytest.skip("Nemotron processor not cached locally")

    rng = np.random.default_rng(7)
    wav = (rng.standard_normal(32000) * 0.2).astype(np.float32)
    full = proc(wav, sampling_rate=16000, is_streaming=False, return_tensors="pt")["input_features"][0]
    fe = proc.feature_extractor
    hop, n_fft, pad_half = fe.hop_length, fe.n_fft, fe.n_fft // 2

    for la in (0, 3, 6):
        proc.set_num_lookahead_tokens(la)
        req0 = proc.num_mel_frames_first_audio_chunk
        req_n = proc.num_mel_frames_per_audio_chunk
        first_s = max(proc.num_samples_first_audio_chunk, (req0 - 1) * hop + pad_half)
        next_win = (req_n - 1) * hop + n_fft
        m0 = proc(wav[:first_s], sampling_rate=16000, is_streaming=True, is_first_audio_chunk=True, return_tensors="pt")[
            "input_features"
        ][0][:req0]
        assert float((m0 - full[:req0]).abs().max()) < 1e-5
        off = req0 * hop - pad_half
        seg1 = NemotronStreamSession._slice_padded(wav, off, next_win)
        m1 = proc(seg1, sampling_rate=16000, is_streaming=True, is_first_audio_chunk=False, return_tensors="pt")[
            "input_features"
        ][0][:req_n]
        assert float((m1 - full[req0 : req0 + req_n]).abs().max()) < 1e-5


def test_aec3_reverse_stream_feeds_native_24khz_frame() -> None:
    audio = audio_io.FullDuplexAudioEngine(tts_engine=Mock(sample_rate=24000), use_aec=False)
    fake_apm = Mock()
    audio._apm = fake_apm
    with audio._out_lock:
        audio._out_ring.append((np.full(240, 0.25, dtype=np.float32), "hello"))
        audio._out_buffered_samples = 240
    out = np.zeros((240, 1), dtype=np.float32)
    audio._output_callback(out, 240, None, Mock(output_underflow=False))
    fake_apm.process_reverse_stream.assert_called_once()
    frame = fake_apm.process_reverse_stream.call_args.args[0]
    assert frame.sample_rate == 24000
    assert frame.samples_per_channel == 240

