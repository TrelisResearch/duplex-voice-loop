"""Unified streaming ASR backends for duplex-voice-loop (Nemotron 3.5 + Moonshine)."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from nemotron_stream_asr import (
    ASR_MODEL_ID,
    SAMPLE_RATE,
    NemotronStreamingASR,
)


class StreamingASRSession(Protocol):
    def feed_audio(self, wav_16k: np.ndarray) -> str: ...
    def flush(self) -> str: ...
    def reset(self) -> None: ...


class _NemotronWrapper:
    def __init__(
        self,
        *,
        device: str = "cpu",
        dtype_name: str = "float32",
        lookahead: int = 3,
        language: str = "en-GB",
        token: str | None = None,
    ) -> None:
        import torch

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        dt = dtype_map.get(dtype_name.lower(), torch.float32)
        if device == "cpu" and dt == torch.float16:
            dt = torch.float32
        self._engine = NemotronStreamingASR(ASR_MODEL_ID, dtype=dt, device=device, token=token)
        self._lookahead = int(lookahead)
        self._language = language
        self._sess = self._engine.new_session(language=self._language, num_lookahead_tokens=self._lookahead)

    def feed_audio(self, wav_16k: np.ndarray) -> str:
        return self._sess.feed_audio(wav_16k)

    def flush(self) -> str:
        return self._sess.flush()

    def reset(self) -> None:
        self._sess = self._engine.new_session(language=self._language, num_lookahead_tokens=self._lookahead)


class _MoonshineWrapper:
    """Ultra-light CPU streaming ASR via moonshine-voice (zero Metal contention with MLX)."""

    def __init__(self, *, language: str = "en") -> None:
        try:
            from moonshine_voice import ModelArch, Transcriber, TranscriptEventListener, get_model_for_language
        except ImportError as exc:
            raise ImportError(
                "moonshine-voice is not installed. Install it on Apple Silicon or pass --asr nemotron."
            ) from exc

        model_path, model_arch = get_model_for_language(language, wanted_model_arch=ModelArch.TINY)
        self._transcriber = Transcriber(model_path=model_path, model_arch=model_arch)
        self._committed_by_id: dict[int, str] = {}
        self._pending_deltas: list[str] = []

        outer = self

        class _Listener(TranscriptEventListener):
            def on_line_text_changed(self, event: Any) -> None:
                line = event.line
                text = str(getattr(line, "text", "") or "").strip()
                lid = int(getattr(line, "line_id", 0))
                prev = outer._committed_by_id.get(lid, "")
                if text.startswith(prev) and len(text) > len(prev):
                    delta = text[len(prev) :]
                    if delta.strip():
                        outer._pending_deltas.append((" " if prev and not delta.startswith(" ") else "") + delta)
                        outer._committed_by_id[lid] = text

            def on_line_completed(self, event: Any) -> None:
                self.on_line_text_changed(event)

        self._listener = _Listener()
        self._transcriber.add_listener(self._listener)
        self._transcriber.start()

    def feed_audio(self, wav_16k: np.ndarray) -> str:
        arr = np.asarray(wav_16k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return ""
        self._transcriber.add_audio(arr.tolist(), SAMPLE_RATE)
        if not self._pending_deltas:
            return ""
        out = "".join(self._pending_deltas)
        self._pending_deltas.clear()
        return out

    def flush(self) -> str:
        self._transcriber.stop()
        out = "".join(self._pending_deltas)
        self._pending_deltas.clear()
        return out

    def reset(self) -> None:
        self._transcriber.stop()
        self._committed_by_id.clear()
        self._pending_deltas.clear()
        self._transcriber.start()


def load_streaming_asr(
    backend: str = "nemotron",
    *,
    device: str = "cpu",
    dtype_name: str = "float32",
    lookahead: int = 3,
    language: str = "en-GB",
    token: str | None = None,
) -> StreamingASRSession:
    """Create a streaming 16 kHz ASR session (`nemotron` or `moonshine`)."""
    name = backend.strip().lower()
    if name == "nemotron":
        return _NemotronWrapper(
            device=device,
            dtype_name=dtype_name,
            lookahead=lookahead,
            language=language,
            token=token,
        )
    if name == "moonshine":
        moon_lang = "en" if not language or language.strip().lower() == "auto" else language.split("-")[0]
        return _MoonshineWrapper(language=moon_lang)
    raise ValueError(f"Unsupported ASR backend {backend!r}; expected 'nemotron' or 'moonshine'")
