"""Opt-in real MLX + CoreAudio speaker check. No microphone is opened."""

import queue
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from audio_io import FullDuplexAudioEngine, KyutaiMLXTTSEngine, QwenTTSEngine, _apply_edge_fade


def test_incremental_playback_and_barge_in():
    check_playback("kyutai")


def check_playback(backend: str, save_to: Path | None = None, word_schedule=None):
    turns = queue.Queue()
    voice_type = KyutaiMLXTTSEngine if backend == "kyutai" else QwenTTSEngine

    class MeasuredVoice(voice_type):
        # A/B recordings use the same startup buffering algorithm on both voices.
        buffer_playout_start = save_to is not None or voice_type.buffer_playout_start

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
                if isinstance(self, KyutaiMLXTTSEngine):
                    caches = (*self._tts.lm.transformer_cache, *self._tts.lm.depformer_cache, *self._tts.mimi.decoder_cache)
                    assert all(c.self_attn.offset == 0 for c in caches)
                turns.put((time.perf_counter(), chunks, markers))

    audio = FullDuplexAudioEngine(tts_engine=MeasuredVoice(speed=1.15), use_aec=False)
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
            start = time.perf_counter()
            audio.enqueue_word("Yesterday")
            if save_to is None:
                assert played.wait(10), "Expected audible Kyutai PCM with only the first word"
            for idx, word in enumerate("I placed an order for a ceramic table lamp".split(), 1):
                time.sleep(max(0, start + idx * 0.08 - time.perf_counter()))
                audio.enqueue_word(word)
            assert played.wait(5), "Expected audible speech before end of input"
            time.sleep(0.25)
            interrupt = time.perf_counter()
            audio.cancel()
            assert audio.buffered_seconds == 0
            reset, _, _ = turns.get(timeout=5)
            played.clear()
            output.clear()
            underflows = audio.output_underflows

            phrase = "I found your order for the ceramic table lamp. Would you like the delivery address?"
            schedule = word_schedule or [(idx * 0.08, word) for idx, word in enumerate(phrase.split())]
            start_second = time.perf_counter()
            for delay, word in schedule:
                time.sleep(max(0, start_second + delay - time.perf_counter()))
                audio.enqueue_word(word)
            assert played.is_set(), "Playback should start before end_speech_turn"
            audio.end_speech_turn()
            finished, chunks, markers = turns.get(timeout=30)
            assert markers == [word for _, word in schedule]
            chunks[0] = _apply_edge_fade(chunks[0], sr=24000, fade_out=False)
            reference = np.concatenate(chunks)
            seconds = reference.size / 24000
            rtf = (finished - start_second) / seconds
            assert rtf < 1.0
            deadline = time.monotonic() + 10
            while (audio.is_speaking or sum(map(len, output)) < reference.size) and time.monotonic() < deadline:
                time.sleep(0.01)
            assert not audio.is_speaking
            assert audio.output_underflows == underflows
            pcm = np.concatenate(output)
            assert np.isfinite(pcm).all() and 0.02 < np.max(np.abs(pcm)) < 1
            # PortAudio can report zero underflows even if the application has fed it silence.
            onset = np.flatnonzero(np.abs(pcm) > 0.005)[0] - np.flatnonzero(np.abs(reference) > 0.005)[0]
            np.testing.assert_array_equal(pcm[onset : onset + reference.size], reference)
            if save_to:
                # Include the leading latency in the WAVs so playback starts on the same clock.
                save_to.parent.mkdir(parents=True, exist_ok=True)
                sf.write(save_to, pcm[:onset + reference.size], 24000)
            print(
                f"{backend}, 24 kHz mono, {seconds:.2f} s, paced RTF {rtf:.3f}, "
                f"first word of paced phrase to audible callback {(first_audible[-1] - start_second) * 1000:.0f} ms, "
                f"interrupted turn to audible callback {(first_audible[0] - start) * 1000:.0f} ms, barge-in to worker reset "
                f"{(reset - interrupt) * 1000:.0f} ms, 0 output underflows"
            )
    finally:
        audio.stop()
