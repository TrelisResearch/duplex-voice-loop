"""Opt-in Metal integration check for text arriving after audible Qwen output."""

import queue
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.signal import resample_poly

from audio_io import create_tts_engine, norm_words
from streaming_asr import load_streaming_asr


def test_qwen_speaks_a_late_suffix_in_the_same_turn():
    voice = create_tts_engine("qwen")
    words = queue.Queue()
    stop = threading.Event()
    audible = threading.Event()

    def render():
        pcm = []
        for chunk, _ in voice.stream_turn(words, stop):
            pcm.append(chunk)
            if np.max(np.abs(chunk)) > 0.02:
                audible.set()
        return np.concatenate(pcm)

    assert voice.supports_word_streaming
    with ThreadPoolExecutor(max_workers=1) as pool:
        for word in "I checked your order".split():
            words.put(word)
        task = pool.submit(render)
        try:
            assert audible.wait(20), "Expected speech before the next words were submitted"
            for word in "for a ceramic table lamp.".split():
                words.put(word)
        finally:
            words.put(None)
        pcm = task.result(timeout=30)
    # Text arriving late must only change wall-clock timing. It must not
    # insert padding tokens, restart the speaker, or change any acoustic codes.
    immediate = np.concatenate(list(voice.stream_chunks("I checked your order for a ceramic table lamp.")))
    np.testing.assert_array_equal(pcm, immediate)
    asr = load_streaming_asr("nemotron", device="mps", lookahead=3)
    signal = np.pad(resample_poly(pcm, 2, 3), (3200, 9600))
    text = "".join(asr.feed_audio(signal[i:i + 1280]) for i in range(0, len(signal), 1280)) + asr.flush()
    transcript = norm_words(text)
    assert "order" in transcript and "lamp" in transcript, text
