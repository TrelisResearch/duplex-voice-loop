"""Self-contained GPU cache-aware streaming wrapper for nvidia/nemotron-3.5-asr-streaming-0.6b.

Designed for Hugging Face ZeroGPU (CPU preload at boot, CUDA inference inside @spaces.GPU)
and live 80 ms full-duplex voice sessions paired with Duplex-Text-0.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import torch

ASR_MODEL_ID = "nvidia/nemotron-3.5-asr-streaming-0.6b"
SAMPLE_RATE = 16000
_LANG_TAG_RE = re.compile(r"<[a-z]{2}(?:-[A-Z]{2})?>")


def resample_to_16k_mono(audio: np.ndarray, src_sr: int) -> np.ndarray:
    """Convert arbitrary mono/stereo numpy audio (int16/int32/float) to 16 kHz mono float32 in [-1, 1]."""
    arr = np.asarray(audio)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        scale = float(max(abs(info.min), info.max))
        wav = arr.astype(np.float32) / scale
    else:
        wav = arr.astype(np.float32)
    if wav.ndim == 2:
        # Handle either (samples, channels) or (channels, samples)
        if wav.shape[0] <= 4 and wav.shape[1] > wav.shape[0]:
            wav = wav.mean(axis=0)
        else:
            wav = wav.mean(axis=1)
    wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)
    wav = np.clip(wav, -1.0, 1.0)
    if src_sr == SAMPLE_RATE or len(wav) < 2:
        return wav
    n_out = max(1, round(len(wav) * (SAMPLE_RATE / float(src_sr))))
    x_old = np.linspace(0.0, 1.0, num=len(wav), endpoint=False, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False, dtype=np.float64)
    return np.interp(x_new, x_old, wav).astype(np.float32)


def float32_to_pcm16_bytes(wav: np.ndarray) -> bytes:
    """Convert float32 audio in [-1, 1] to little-endian 16-bit PCM bytes."""
    if wav.size == 0:
        return b""
    clipped = np.clip(wav, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def pcm16_bytes_to_float32(pcm16: bytes) -> np.ndarray:
    """Convert little-endian 16-bit PCM bytes to float32 mono samples in [-1, 1]."""
    if not pcm16:
        return np.zeros(0, dtype=np.float32)
    n_bytes = len(pcm16) - (len(pcm16) % 2)
    if n_bytes <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(pcm16[:n_bytes], dtype="<i2").astype(np.float32) / 32768.0


class NemotronStreamingASR:
    """Reusable model holder (CPU preload at boot, fast .to(device) inside GPU worker)."""

    def __init__(
        self,
        model_id: str = ASR_MODEL_ID,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cpu",
        token: str | None = None,
    ) -> None:
        from transformers import AutoProcessor, Nemotron3_5AsrForRNNT

        self.model_id = model_id
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(model_id, token=token)
        self.model = Nemotron3_5AsrForRNNT.from_pretrained(model_id, dtype=dtype, token=token).to(device).eval()

    def ensure_device(self, device: str | torch.device) -> None:
        target = torch.device(device)
        cur = next(self.model.parameters()).device
        if cur != target:
            self.model.to(target)
            rnn = getattr(self.model.decoder, "rnn", None)
            if rnn is not None and hasattr(rnn, "flatten_parameters"):
                rnn.flatten_parameters()

    def new_session(
        self,
        *,
        language: str = "en-US",
        num_lookahead_tokens: int = 3,
        max_symbols_per_step: int = 10,
    ) -> NemotronStreamSession:
        return NemotronStreamSession(
            self,
            language=language,
            num_lookahead_tokens=num_lookahead_tokens,
            max_symbols_per_step=max_symbols_per_step,
        )


class NemotronStreamSession:
    """Per-call incremental cache-aware streaming RNN-T recognizer."""

    def __init__(
        self,
        holder: NemotronStreamingASR,
        *,
        language: str = "en-US",
        num_lookahead_tokens: int = 3,
        max_symbols_per_step: int = 10,
    ) -> None:
        from tokenizers.decoders import DecodeStream
        from transformers.models.nemotron3_5_asr.modeling_nemotron3_5_asr import (
            Nemotron3_5AsrRNNTDecoderCache,
        )

        self.holder = holder
        self.proc = holder.processor
        self.model = holder.model
        self.device = next(self.model.parameters()).device
        self.dtype = next(self.model.parameters()).dtype
        self.language = language
        self.la = int(num_lookahead_tokens)
        self.max_symbols_per_step = int(max_symbols_per_step)
        self.blank_id = int(self.model.config.blank_token_id)

        self.proc.set_num_lookahead_tokens(self.la)
        self.req_first_frames = int(self.proc.num_mel_frames_first_audio_chunk)
        self.req_next_frames = int(self.proc.num_mel_frames_per_audio_chunk)
        self.hop = int(self.proc.feature_extractor.hop_length)
        self.win = int(self.proc.feature_extractor.win_length)
        self.n_fft = int(getattr(self.proc.feature_extractor, "n_fft", self.win))
        self.pad_half = self.n_fft // 2
        # Match full-utterance center=True STFT (pads n_fft//2 = 256 samples on each side) to <1e-6 log-mel diff:
        # chunk 0 uses center=True; chunks >= 1 use center=False starting at req_first_frames * hop - n_fft // 2.
        self.first_samples = max(
            int(getattr(self.proc, "num_samples_first_audio_chunk", 0)),
            (self.req_first_frames - 1) * self.hop + self.pad_half,
        )
        self.step_samples = self.req_next_frames * self.hop
        self.next_window_samples = (self.req_next_frames - 1) * self.hop + self.n_fft
        self.next_start_offset = self.req_first_frames * self.hop - self.pad_half

        self.prompt_ids = self.proc._resolve_prompt_ids(language, 1).to(self.device)
        self._enc_cache: Any = None
        self._pad_cache: Any = None
        self._dec_cache = Nemotron3_5AsrRNNTDecoderCache(self.model.config)
        self._last_tok = torch.full((1, 1), self.blank_id, dtype=torch.long, device=self.device)
        with torch.inference_mode():
            self._dec_out = self.model.decoder(self._last_tok, cache=self._dec_cache)
        self._dstream = DecodeStream(skip_special_tokens=True)

        self._audio_buf = np.zeros(0, dtype=np.float32)
        self._cursor = 0
        self._chunk_idx = 0
        self.n_chunks_processed = 0
        self.total_decode_ms = 0.0

    @staticmethod
    def _slice_padded(buf: np.ndarray, start: int, length: int) -> np.ndarray:
        """Slice buf[start : start + length] with zero-padding when start < 0 (la=0) or past the end."""
        left_pad = max(0, -start)
        s = max(0, start)
        end = start + length
        body = buf[s : max(s, min(len(buf), end))]
        right_pad = max(0, length - left_pad - len(body))
        if left_pad or right_pad:
            return np.pad(body, (left_pad, right_pad))
        return body

    def _extract_mel(self, seg: np.ndarray, *, is_first: bool, req_frames: int) -> torch.Tensor:
        inp = self.proc(
            seg,
            sampling_rate=SAMPLE_RATE,
            language=self.language,
            is_streaming=True,
            is_first_audio_chunk=is_first,
            return_tensors="pt",
        )
        feats = inp["input_features"]
        if feats.shape[1] > req_frames:
            feats = feats[:, :req_frames, :]
        elif feats.shape[1] < req_frames:
            pad = torch.zeros(
                (feats.shape[0], req_frames - feats.shape[1], feats.shape[2]),
                dtype=feats.dtype,
            )
            feats = torch.cat([feats, pad], dim=1)
        return feats

    @torch.inference_mode()
    def _decode_chunk(self, seg: np.ndarray, *, is_first: bool, req_frames: int) -> str:
        feats = self._extract_mel(seg, is_first=is_first, req_frames=req_frames).to(
            device=self.device, dtype=self.dtype
        )
        if is_first:
            enc_out = self.model.get_audio_features(
                input_features=feats,
                prompt_ids=self.prompt_ids,
                num_lookahead_tokens=self.la,
                use_cache=True,
                output_attention_mask=False,
            )
        else:
            enc_out = self.model.get_audio_features(
                input_features=feats,
                prompt_ids=self.prompt_ids,
                cache=self._enc_cache,
                padding_cache=self._pad_cache,
                num_lookahead_tokens=self.la,
                use_cache=True,
                output_attention_mask=False,
            )
        self._enc_cache = enc_out.cache
        self._pad_cache = enc_out.padding_cache
        pool = enc_out.pooler_output

        pieces: list[str] = []
        for t in range(pool.shape[1]):
            enc_t = pool[:, t : t + 1, None, :]
            for _ in range(self.max_symbols_per_step):
                logits = self.model.joint(
                    encoder_hidden_states=enc_t,
                    decoder_hidden_states=self._dec_out[:, None, :, :],
                )
                pred = int(logits.argmax(dim=-1).item())
                if pred == self.blank_id:
                    break
                piece = self._dstream.step(self.proc.tokenizer._tokenizer, pred)
                if piece:
                    pieces.append(piece)
                self._last_tok.fill_(pred)
                self._dec_out = self.model.decoder(self._last_tok, cache=self._dec_cache)
        self.n_chunks_processed += 1
        text = "".join(pieces)
        if "<" in text:
            text = _LANG_TAG_RE.sub("", text)
        return text

    @torch.inference_mode()
    def feed_audio(self, samples_16k: np.ndarray) -> str:
        """Append 16 kHz mono float32 samples and decode every complete streaming chunk ready so far."""
        if samples_16k.size > 0:
            self._audio_buf = np.concatenate([self._audio_buf, np.asarray(samples_16k, dtype=np.float32)])

        emitted: list[str] = []
        if self._chunk_idx == 0:
            if len(self._audio_buf) < self.first_samples:
                return ""
            seg0 = self._audio_buf[: self.first_samples]
            delta = self._decode_chunk(seg0, is_first=True, req_frames=self.req_first_frames)
            if delta:
                emitted.append(delta)
            self._chunk_idx = 1
            self._cursor = self.next_start_offset

        while self._cursor + self.next_window_samples <= len(self._audio_buf):
            seg = self._slice_padded(self._audio_buf, self._cursor, self.next_window_samples)
            delta = self._decode_chunk(seg, is_first=False, req_frames=self.req_next_frames)
            if delta:
                emitted.append(delta)
            self._cursor += self.step_samples
            self._chunk_idx += 1

        # Trim already-consumed audio prefix to bound memory on long calls.
        if self._cursor > self.n_fft * 4:
            drop = self._cursor - self.n_fft
            self._audio_buf = self._audio_buf[drop:]
            self._cursor -= drop

        return "".join(emitted)

    @torch.inference_mode()
    def flush(self) -> str:
        """Pad and decode any remaining tail samples at the end of an audio clip."""
        emitted: list[str] = []
        if self._chunk_idx == 0 and len(self._audio_buf) > 0:
            seg0 = self._slice_padded(self._audio_buf, 0, self.first_samples)
            delta = self._decode_chunk(seg0, is_first=True, req_frames=self.req_first_frames)
            if delta:
                emitted.append(delta)
            self._chunk_idx = 1
            self._cursor = self.next_start_offset
        if self._cursor < len(self._audio_buf):
            seg = self._slice_padded(self._audio_buf, self._cursor, self.next_window_samples)
            delta = self._decode_chunk(seg, is_first=False, req_frames=self.req_next_frames)
            if delta:
                emitted.append(delta)
            self._cursor = len(self._audio_buf)
            self._chunk_idx += 1
        return "".join(emitted)
