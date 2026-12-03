"""Continuous 16 kHz microphone capture for the 80 ms full-duplex loop."""

from __future__ import annotations

import collections
import contextlib
import threading
from pathlib import Path
from typing import Any

import numpy as np

MIC_SAMPLE_RATE = 16000


class MicCapture:
    """Persistent 16 kHz mono microphone stream with optional debug WAV recording."""

    def __init__(self, *, record_path: Path | None = None) -> None:
        self._record_path = record_path
        self._mic_lock = threading.Lock()
        self._mic_ring: collections.deque[np.ndarray] = collections.deque()
        self._rec_mic: list[np.ndarray] = []
        self._in_stream: Any = None
        self._running = False

    def start(self) -> None:
        if self._running:
            return
        import sounddevice as sd

        self._running = True
        self._in_stream = sd.InputStream(
            samplerate=MIC_SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=160,  # 10 ms frames
            callback=self._input_callback,
        )
        try:
            self._in_stream.start()
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        self._running = False
        if self._in_stream is not None:
            with contextlib.suppress(Exception):
                self._in_stream.stop()
            with contextlib.suppress(Exception):
                self._in_stream.close()
            self._in_stream = None
        if self._record_path is not None and self._rec_mic:
            self._write_recording(self._record_path)

    def _input_callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        del frames, time_info, status
        mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
        with self._mic_lock:
            self._mic_ring.append(mono)
            if self._record_path is not None:
                self._rec_mic.append(mono)

    def drain_mic_16k(self) -> np.ndarray:
        with self._mic_lock:
            if not self._mic_ring:
                return np.empty(0, dtype=np.float32)
            chunks = list(self._mic_ring)
            self._mic_ring.clear()
        return np.concatenate(chunks, axis=0)

    def _write_recording(self, path: Path) -> None:
        import soundfile as sf

        mic = np.concatenate(self._rec_mic, axis=0)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), np.clip(mic, -1.0, 1.0), MIC_SAMPLE_RATE, subtype="PCM_16")
