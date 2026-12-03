"""Opt-in real MLX + CoreAudio speaker check for Kyutai TTS 1.6B. No microphone is opened."""

import queue
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from audio_io import FullDuplexAudioEngine, KyutaiMLXTTSEngine, _apply_edge_fade


def test_incremental_kyutai_playback():
    check_playback()


def check_playback(save_to: Path | None = None, word_schedule=None):
    turns = queue.Queue()

    class MeasuredKyutai(KyutaiMLXTTSEngine):
        def stream_turn(self, words, stop_event):
            chunks = []
            markers = []
            frames = super().stream_turn(words, stop_event)
            try:
                for pcm, marker in frames:
                    chunks.append(pcm)
                    if marker:
                        markers.extend(marker.split())
                    yield pcm, marker
            finally:
                frames.close()
                caches = (*self._tts.lm.transformer_cache, *self._tts.lm.depformer_cache, *self._tts.mimi.decoder_cache)
                assert all(c.self_attn.offset == 0 for c in caches)
                turns.put((time.perf_counter(), chunks, markers))

    audio = FullDuplexAudioEngine(tts_engine=MeasuredKyutai(speed=1.15), use_aec=False)
    ready = Future()
    audio._tts_thread = threading.Thread(target=audio._warm_and_serve, args=(ready,), name="duplex-tts", daemon=True)
    audio._tts_thread.start()
    played = threading.Event()
    output = []
    first_audible = []

    def speaker(outdata, frames, timing, status):
        audio._output_callback(outdata, frames, timing, status)
        output.append(outdata[:, 0].copy())
        if not played.is_set() and np.max(np.abs(outdata)) > 0.005:
            first_audible.append(time.perf_counter())
            played.set()

    try:
        ready.result(timeout=300)
        turns.get_nowait()  # Discard silent startup warmup.
        with sd.OutputStream(samplerate=24000, channels=1, dtype="float32", blocksize=240, callback=speaker):
            phrase = "I found your order for the ceramic table lamp. Would you like the delivery address?"
            schedule = word_schedule or [(idx * 0.08, word) for idx, word in enumerate(phrase.split())]
            start_t = time.perf_counter()
            for delay, word in schedule:
                time.sleep(max(0, start_t + delay - time.perf_counter()))
                audio.enqueue_word(word)
            assert played.wait(10), "Playback should start before end_speech_turn"
            audio.end_speech_turn()
            finished, chunks, markers = turns.get(timeout=30)
            assert markers == [word for _, word in schedule]
            chunks[0] = _apply_edge_fade(chunks[0], sr=24000, fade_out=False)
            reference = np.concatenate(chunks)
            seconds = reference.size / 24000
            rtf = (finished - start_t) / seconds
            assert rtf < 1.0
            deadline = time.monotonic() + 10
            while (audio.is_speaking or sum(map(len, output)) < reference.size) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not audio.is_speaking
            assert audio.output_underflows == 0
            pcm = np.concatenate(output)
            assert np.isfinite(pcm).all() and 0.02 < np.max(np.abs(pcm)) < 1
            onset = np.flatnonzero(np.abs(pcm) > 0.005)[0] - np.flatnonzero(np.abs(reference) > 0.005)[0]
            np.testing.assert_array_equal(pcm[onset : onset + reference.size], reference)
            if save_to:
                save_to.parent.mkdir(parents=True, exist_ok=True)
                sf.write(save_to, pcm[: onset + reference.size], 24000)
            print(
                f"kyutai, 24 kHz mono, {seconds:.2f} s, paced RTF {rtf:.3f}, "
                f"first word to audible callback {(first_audible[-1] - start_t) * 1000:.0f} ms, 0 output underflows"
            )
    finally:
        audio.stop()
