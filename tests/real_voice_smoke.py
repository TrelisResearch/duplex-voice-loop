"""Opt-in synthesis-to-recognition checks using real weights on an Apple Silicon Mac."""

import numpy as np
import pytest
from scipy.signal import resample_poly

from audio_io import create_tts_engine, norm_words
from streaming_asr import load_streaming_asr


@pytest.mark.parametrize("backend", ["phonon", "pocket", "kyutai", "qwen"])
def test_spoken_order_survives_roundtrip(backend):
    if backend == "qwen":
        pytest.importorskip("qwentts_cpp", reason="Install --extra qwen to verify Qwen speech")
    if backend == "kyutai":
        import mlx.core as mx

        mx.random.seed(0)
    elif backend == "pocket":
        import torch

        torch.manual_seed(0)
    phrase = "I found your order for the ceramic table lamp."
    tts = create_tts_engine(backend, speed=1.15)
    samples = np.concatenate(list(tts.stream_chunks(phrase)))
    assert np.isfinite(samples).all() and np.any(samples)
    asr = load_streaming_asr("nemotron", device="mps", lookahead=0)
    pcm = np.pad(resample_poly(samples, 16000, tts.sample_rate), (3200, 8000))
    transcript = "".join(asr.feed_audio(pcm[i:i + 1280]) for i in range(0, pcm.size, 1280)) + asr.flush()
    words = norm_words(transcript)
    assert "order" in words and "lamp" in words, transcript
