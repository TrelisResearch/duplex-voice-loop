"""Full-duplex Mac audio engine: continuous 16 kHz mic + WebRTC AEC3 + streaming speech synthesis.

Designed for 80 ms (12.5 Hz) real-time operation on Apple Silicon:
- Persistent `sounddevice` mic (16 kHz) and speaker (24 kHz) streams
- Optional WebRTC AEC3 + noise suppression via `livekit.rtc.AudioProcessingModule` (native 24 kHz reverse reference)
- Incremental Kyutai MLX and Qwen Metal on Apple Silicon and Phonon, PocketTTS or Kokoro on CPU
- On barge-in, cancel word-streaming turns immediately or fade out up to 150 ms of the current CPU TTS clause
"""

from __future__ import annotations

import collections
import contextlib
import itertools
import json
import logging
import platform
import queue
import re
import threading
import time
import warnings
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from spoken_text import spoken_word

MIC_SAMPLE_RATE = 16000
TTS_SAMPLE_RATE = 24000
CALLER_CONTINUATION_S = 0.48
BARGE_IN_GRACE_MS = 150

_CLEAN_TTS_RE = re.compile(r"<[^>]+>|\[[^\]]*\]|\*+|`+")
_WS_RE = re.compile(r"\s+")
_SENT_BOUNDARY_RE = re.compile(r"[.!?](?:\s+|$)")
_CLAUSE_END_RE = re.compile(r"^(.+?[,;:])(\s+)(.*)$", re.DOTALL)

# Brief vocal acknowledgments flushed immediately instead of waiting for a full sentence.
SHORT_BACKCHANNELS: frozenset[str] = frozenset(
    {
        "mm-hmm",
        "mhm",
        "mmhmm",
        "uh-huh",
        "uhhuh",
        "yeah",
        "yep",
        "yup",
        "right",
        "okay",
        "ok",
        "got it",
        "i see",
        "sure",
        "oh",
        "oh no",
        "hmm",
        "yes",
        "uh",
        "nice",
        "wow",
    }
)


def clean_for_tts(text: str) -> str:
    cleaned = _CLEAN_TTS_RE.sub(" ", text)
    return _WS_RE.sub(" ", cleaned).strip()


def is_short_backchannel(text: str) -> bool:
    norm = re.sub(r"[^a-z\s-]", "", text.lower()).strip()
    if not norm:
        return False
    if norm in SHORT_BACKCHANNELS:
        return True
    parts = norm.split()
    return 1 <= len(parts) <= 2 and all(p in SHORT_BACKCHANNELS for p in parts)


_ABBREV_END_RE = re.compile(r"\b(?:dr|mr|mrs|ms|prof|st|jr|sr|vs|etc)\.$", re.IGNORECASE)
_AMBIGUOUS_PERIOD_RE = re.compile(r"(?:\d|\b[A-Za-z]|\b(?:[A-Za-z]\.)+[A-Za-z])\.$")
INTERRUPT_WORDS = frozenset({"stop", "wait"})


class WordStreamBuffer:
    """Split LLM deltas at word boundaries, including markup spanning multiple deltas."""

    _quotes = str.maketrans("‘’“”", "''\"\"")

    def __init__(self, *, language: str = "en") -> None:
        self.language = language
        self.clear()

    def clear(self) -> None:
        self._tail = ""
        self._closing = ""
        self._recent: collections.deque[str] = collections.deque(maxlen=4)

    def push(self, piece: str) -> list[str]:
        ready = []
        for ch in piece.translate(self._quotes):
            if self._closing:
                if ch == self._closing:
                    self._closing = ""
                continue
            if ch in "*`":
                continue
            if ch in "<[":
                self._closing = ">" if ch == "<" else "]"
            elif not ch.isspace():
                self._tail += ch
                continue
            if self._tail:
                ready.extend(self._complete_word())
        if self._tail and self.ends_sentence():
            ready.extend(self._complete_word())
        return ready

    def _complete_word(self) -> list[str]:
        word = self._tail
        self._tail = ""
        spoken = spoken_word(word, self._recent[-1] if self._recent else "", self.language)
        self._recent.append(word)
        return spoken.split()

    def flush(self) -> list[str]:
        words = self._complete_word() if self._tail else []
        self.clear()
        return words

    def has_text(self) -> bool:
        return bool(self._tail or self._recent)

    def ends_sentence(self) -> bool:
        last = self._tail or (self._recent[-1] if self._recent else "")
        last = last.rstrip("\"')")
        return last.endswith((".", "!", "?")) and not (_ABBREV_END_RE.search(last) or _AMBIGUOUS_PERIOD_RE.search(last))

    def is_backchannel_only(self) -> bool:
        return is_short_backchannel(" ".join([*self._recent, self._tail]))


class SpeechClauseBuffer:
    """Incrementally buffers 80 ms tokens into natural TTS clauses and instant backchannels."""

    def __init__(self, min_clause_words: int = 5, max_words: int = 8) -> None:
        self.min_clause_words = min_clause_words
        self.max_words = max_words
        self._buf = ""

    def push(self, piece: str) -> None:
        if piece:
            self._buf += piece

    def clear(self) -> None:
        self._buf = ""

    def has_text(self) -> bool:
        return bool(clean_for_tts(self._buf))

    def is_backchannel_only(self) -> bool:
        clean = clean_for_tts(self._buf)
        return bool(clean) and is_short_backchannel(clean)

    def ends_sentence(self) -> bool:
        clean = clean_for_tts(self._buf)
        if not clean or clean[-1] not in ".!?":
            return False
        return not (_ABBREV_END_RE.search(clean) or _AMBIGUOUS_PERIOD_RE.search(clean))

    def pop_ready(self, *, force: bool = False) -> str | None:
        raw = self._buf
        if not raw or not raw.strip():
            if force:
                self._buf = ""
            return None

        if force:
            out = clean_for_tts(raw)
            self._buf = ""
            return out if any(ch.isalnum() for ch in out) else None

        # 1. Flush complete sentence when followed by whitespace (skipping titles like "Dr. Patel" and decimals),
        # or immediately for standalone punctuated backchannels like "Mm-hmm.".
        for m_end in _SENT_BOUNDARY_RE.finditer(raw):
            end_pos = m_end.start() + 1
            sep = raw[end_pos : m_end.end()]
            cand = clean_for_tts(raw[:end_pos])
            if not any(ch.isalnum() for ch in cand) or _ABBREV_END_RE.search(cand):
                continue
            if sep or is_short_backchannel(cand):
                self._buf = raw[m_end.end() :]
                return cand

        # 2. Flush natural clause boundary (or standalone short backchannel followed by comma + space).
        m_clause = _CLAUSE_END_RE.match(raw)
        if m_clause:
            cand = clean_for_tts(m_clause.group(1))
            rest = m_clause.group(3)
            if any(ch.isalnum() for ch in cand) and (
                len(cand.split()) >= self.min_clause_words
                or (is_short_backchannel(cand) and not rest.strip())
            ):
                self._buf = rest
                return cand

        # 3. Bound latency on long unpunctuated runs without splitting mid-word.
        boundary = re.search(r"\s+(?=\S*$)", raw)
        if boundary and len(raw[:boundary.start()].split()) >= self.max_words:
            cand = clean_for_tts(raw[:boundary.start()])
            self._buf = raw[boundary.end():]
            return cand
        return None


_NORM_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")


def norm_words(text: str) -> list[str]:
    return _NORM_WORD_RE.findall(text.lower().replace("’", "'"))


# Protect these only when they acknowledge a caller who was already talking.
_LISTENING_PHRASES = {"i hear you", "i see what you mean", "that makes sense", "i understand", "i'm listening"}


def is_likely_self_echo(
    asr_text: str,
    active_agent_words: Sequence[str],
    *,
    caller_recently_spoke: bool = False,
) -> bool:
    """Detect residual loudspeaker echo matching the agent's own active TTS words."""
    if not active_agent_words:
        return False
    words = norm_words(asr_text)
    if not words:
        return False
    agent_set = set(active_agent_words)
    if len(words) == 1:
        if caller_recently_spoke:
            return False
        return len(words[0]) >= 5 and words[0] in agent_set
    reference = list(active_agent_words)
    if any(reference[i:i + len(words)] == words for i in range(len(reference) - len(words) + 1)):
        return True
    matched = sum(1 for w in words if w in agent_set)
    thresh = 0.85 if caller_recently_spoke else 0.75
    if caller_recently_spoke and len(words) < 3:
        return False
    return (matched / float(len(words))) >= thresh


class PlaybackEchoFilter:
    """Wait briefly for context when a single ASR word also occurs in playback."""

    def __init__(self) -> None:
        self.pending = ""
        self.since = 0.0
        self.drop_on_timeout = False

    def feed(self, delta: str, now: float, words: Sequence[str], recent: bool) -> str:
        released = ""
        if self.pending and (now - self.since > 0.48 or not words):
            released = "" if self.drop_on_timeout else self.pending
            self.pending = ""
        if not delta:
            return released
        if self.pending:
            delta, self.pending = self.pending + delta, ""
        tokens = norm_words(delta)
        if len(tokens) == 1 and tokens[0] in words:
            self.pending, self.since = delta, now
            self.drop_on_timeout = tokens[0] in INTERRUPT_WORDS or is_likely_self_echo(delta, words, caller_recently_spoke=recent)
            return released
        if is_likely_self_echo(delta, words, caller_recently_spoke=recent):
            return released
        return released + delta


def _tempo_chunks(chunks: Iterable[np.ndarray], rate: int, speed: float) -> Iterator[np.ndarray]:
    """Feed a stateful pitch-preserving tempo filter, including its final buffered samples."""
    if speed == 1:
        yield from chunks
        return
    import av

    graph = av.filter.Graph()
    graph.threads = 1
    source = graph.add_abuffer(sample_rate=rate, format="flt", layout="mono")
    graph.link_nodes(source, graph.add("atempo", str(speed)), graph.add("abuffersink"))
    graph.configure()
    for chunk in itertools.chain(chunks, (None,)):
        frame = None
        if chunk is not None:
            if not chunk.size:
                continue  # Some streaming engines signal completion with an empty audio result.
            frame = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="flt", layout="mono")
            frame.sample_rate = rate
        graph.push(frame)
        with contextlib.suppress(av.error.BlockingIOError, av.error.EOFError):
            while True:
                yield graph.pull().to_ndarray().reshape(-1)


def _apply_edge_fade(
    wav: np.ndarray,
    sr: int = TTS_SAMPLE_RATE,
    fade_ms: float = 3.5,
    *,
    fade_in: bool = True,
    fade_out: bool = True,
) -> np.ndarray:
    if wav.size == 0:
        return wav
    n = min(int(sr * fade_ms / 1000.0), wav.size // 4)
    if n <= 1:
        return wav
    out = wav.copy()
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    if fade_in:
        out[:n] *= ramp
    if fade_out:
        out[-n:] *= ramp[::-1]
    return out


class PhononTTSEngine:
    """Streaming Gradium Phonon-31m-en (Apache 2.0 Rust CPU runtime, 24 kHz, zero GPU/Metal contention)."""

    PREDEFINED_VOICES: tuple[str, ...] = (
        "Hadley",
        "Harper",
        "Juniper",
        "Everly",
        "Easton",
        "Preston",
        "Trevor",
        "Miles",
    )
    DEFAULT_MODEL_ID = "hf://gradium/phonon-31m-en"

    def __init__(
        self,
        voice: str = "Hadley",
        *,
        speed: float = 1.0,
        quant: str = "q8_0",
        temperature: float = 0.15,
        model_id: str = DEFAULT_MODEL_ID,
        num_threads: int = 2,
    ) -> None:
        import ptts  # type: ignore[import-not-found]

        ptts.set_num_threads(max(1, int(num_threads)))
        self._tts = ptts.TTS(model_id, lang="en", quant=quant)
        self.sample_rate = int(self._tts.sample_rate)
        self.voice = voice
        self.speed = float(speed)
        self.temperature = float(temperature)
        self.quant = quant

    def stream_chunks(
        self,
        text: str,
        *,
        voice: str | None = None,
        stop_event: threading.Event | None = None,
        subchunk_samples: int = 3840,
    ):
        clean = clean_for_tts(text)
        if not clean or (stop_event is not None and stop_event.is_set()):
            return
        vid = voice or self.voice
        if vid not in self.PREDEFINED_VOICES:
            vid = "Hadley"

        def _raw_subchunks() -> Iterator[np.ndarray]:
            voiced_yet = False
            skipped = 0
            buf = np.zeros(0, dtype=np.float32)
            step = max(1920, int(subchunk_samples))
            with self._tts.stream(clean, voice=vid, temperature=self.temperature) as stream:
                for chunk in stream:
                    if stop_event is not None and stop_event.is_set():
                        stream.close()
                        return
                    arr = np.clip(np.asarray(chunk, dtype=np.float32).reshape(-1), -0.98, 0.98)
                    if arr.size == 0:
                        continue
                    rms = float(np.sqrt(np.mean(arr * arr)))
                    if not voiced_yet:
                        if rms < 0.008 and skipped < 2:
                            skipped += 1
                            continue
                        voiced_yet = True
                    elif rms < 0.0015 and arr.size > 2400:
                        arr = arr[:2400]
                    buf = arr if buf.size == 0 else np.concatenate([buf, arr], axis=0)
                    while buf.size >= step:
                        if stop_event is not None and stop_event.is_set():
                            stream.close()
                            return
                        yield buf[:step]
                        buf = buf[step:]
            if buf.size > 0 and not (stop_event is not None and stop_event.is_set()):
                yield buf

        for arr in _tempo_chunks(_raw_subchunks(), self.sample_rate, self.speed):
            if stop_event is not None and stop_event.is_set():
                break
            if arr.size > 0:
                yield np.clip(arr, -0.98, 0.98)


class PocketTTSEngine:
    """Streaming Kyutai PocketTTS engine (24 kHz CPU, expressive speech + natural backchannels)."""

    PREDEFINED_VOICES: tuple[str, ...] = (
        "alba",
        "marius",
        "cosette",
        "jean",
        "fantine",
        "javert",
        "eponine",
        "azelma",
    )

    def __init__(self, voice: str = "alba", *, speed: float = 1.15, quantize: bool = True) -> None:
        from pocket_tts import TTSModel

        self.model = TTSModel.load_model(quantize=quantize)
        self.sample_rate = int(self.model.sample_rate)
        self.voice = voice
        self.speed = speed
        self.quantize = quantize
        warnings.filterwarnings("ignore", message=r"Currently, qnnpack incorrectly ignores reduce_range.*", module=r"torch\._ops")
        self._state_cache: dict[str, Any] = {}
        self._get_state(voice)

    def _get_state(self, voice: str) -> Any:
        if voice not in self._state_cache:
            self._state_cache[voice] = self.model.get_state_for_audio_prompt(voice)
        return self._state_cache[voice]

    def stream_chunks(
        self,
        text: str,
        *,
        voice: str | None = None,
        stop_event: threading.Event | None = None,
    ):
        import torch

        clean = clean_for_tts(text)
        if not clean:
            return
        state = self._get_state(voice or self.voice)
        with torch.inference_mode(False), torch.no_grad():
            chunks = self.model.generate_audio_stream(state, clean, copy_state=True, stop=stop_event)
            samples = (chunk.detach().cpu().float().numpy().reshape(-1) for chunk in chunks if chunk.numel())
            for arr in _tempo_chunks(samples, self.sample_rate, self.speed):
                if stop_event is not None and stop_event.is_set():
                    break
                if arr.size > 0:
                    yield np.clip(arr, -0.98, 0.98)


def _playout_start(frames, sample_rate):
    """Keep enough PCM to play through slow token arrivals. Preserve every packet and marker."""
    startup = []
    samples = 0
    target = round(sample_rate * 0.32)
    start = time.monotonic()
    first_packet = None
    for pcm, marker in frames:
        now = time.monotonic()
        if pcm.size:
            if first_packet is None:
                first_packet = now
            samples += pcm.size
            startup.append((pcm, marker))
        if not startup:
            continue
        if samples >= target and now - first_packet > 0.26:
            # Discount model startup. Slow delivery of the first four 80 ms
            # codec frames calls for extra headroom on irregular LLM input.
            target = round(sample_rate * 0.96)
        if samples >= target or now - start >= 1.8:
            break
    yield from startup
    for pcm, marker in frames:
        if pcm.size:
            yield pcm, marker


class _WordStreamingTTS:
    supports_word_streaming = True
    sample_rate = 24000
    buffer_playout_start = False

    def stream_turn(self, words: queue.Queue[str | None], stop_event: threading.Event):
        """Yield PCM and playback word markers. None closes the input side of one turn."""
        markers = []

        def samples():
            with contextlib.closing(self._frames(words, stop_event)) as frames:
                packets = _playout_start(frames, self.sample_rate) if self.buffer_playout_start else frames
                for pcm, marker in packets:
                    if marker:
                        markers.append(marker)
                    yield pcm

        for pcm in _tempo_chunks(samples(), self.sample_rate, self.speed):
            if stop_event.is_set():
                break
            yield np.clip(pcm, -0.98, 0.98), " ".join(markers) or None
            markers.clear()

    def stream_chunks(self, text: str, *, stop_event: threading.Event | None = None) -> Iterator[np.ndarray]:
        buffer = WordStreamBuffer()
        words = queue.Queue()
        for word in buffer.push(text) + buffer.flush():
            words.put(word)
        words.put(None)
        for pcm, _ in self.stream_turn(words, stop_event or threading.Event()):
            yield pcm


class KyutaiMLXTTSEngine(_WordStreamingTTS):
    """Single-speaker delayed-streams TTS. The worker owns all model and codec state."""

    PREDEFINED_VOICES = (
        "vctk/p333_023.wav",
        "vctk/p300_023.wav",
        "vctk/p299_023.wav",
        "vctk/p244_023.wav",
        "voice-donations/Selfie_enhanced.wav",
        "voice-donations/Butter_enhanced.wav",
        "vctk/p360_023.wav",
        "vctk/p254_023.wav",
    )

    def __init__(self, voice: str = PREDEFINED_VOICES[0], *, quantize: bool = True, speed: float = 1.0, n_q: int = 24):
        if voice not in self.PREDEFINED_VOICES:
            raise ValueError(f"Unknown Kyutai voice {voice!r}. Available voices: {', '.join(self.PREDEFINED_VOICES)}")
        self.voice = voice
        if n_q not in (16, 24):
            raise ValueError("Kyutai supports 16 or 24 codebooks")
        self.n_q = n_q
        self.quantize = quantize
        self.speed = speed
        self._tts = None

    def _load(self) -> None:
        import mlx.core as mx
        import mlx.nn as nn
        import sentencepiece
        from huggingface_hub import hf_hub_download

        from moshi_mlx import models
        from moshi_mlx.models.tts import DEFAULT_DSM_TTS_REPO, TTSModel
        from moshi_mlx.modules.conditioner import ConditionTensor

        def checkpoint(name: str) -> str:
            return hf_hub_download(DEFAULT_DSM_TTS_REPO, name)

        raw = json.loads(Path(checkpoint("config.json")).read_text())
        cfg = models.LmConfig.from_config_dict(raw)
        cfg.transformer.max_seq_len = cfg.transformer.context
        # Keep the checkpoint's full weight-sharing schedule for the weight loader.
        cfg.depformer.num_slices = cfg.audio_codebooks = self.n_q
        cfg.audio_delays = cfg.audio_delays[: self.n_q]
        model = models.Lm(cfg)
        model.set_dtype(mx.bfloat16)
        model.load_pytorch_weights(checkpoint(raw["moshi_name"]), cfg)
        if self.quantize:
            nn.quantize(model.depformer, bits=8)
            for layer in model.transformer.layers:
                nn.quantize(layer.self_attn, bits=8)
                nn.quantize(layer.gating, bits=8)
        # Several codebooks use the same transformer and input projection.
        shared = {}
        for layer, index in zip(model.depformer.slices, cfg.depformer.weights_per_step_schedule, strict=False):
            layer.transformer, layer.linear_in = shared.setdefault(index, (layer.transformer, layer.linear_in))
        # Strict-load all codec weights. MLX Mimi decodes exactly frame.shape[1] codebooks.
        mimi = models.mimi.Mimi(models.mimi_202407(raw["dep_q"]))
        mimi.load_pytorch_weights(checkpoint(raw["mimi_name"]))
        tokenizer = sentencepiece.SentencePieceProcessor(model_file=checkpoint(raw["tokenizer_name"]))
        tts = TTSModel(model, mimi, tokenizer, n_q=self.n_q, raw_config=raw)
        voice_path = Path(hf_hub_download(tts.voice_repo, self.voice + tts.voice_suffix))
        attrs = tts.make_condition_attributes([voice_path], 2.0)
        provider = model.condition_provider
        self._condition = ConditionTensor(sum(provider.condition_tensor(k, v).tensor for k, v in attrs.text.items()))
        self._speaker = provider.conditioners["speaker_wavs"].condition(attrs.tensor["speaker_wavs"])
        mx.eval(model.parameters(), self._condition.tensor, self._speaker)
        mx.clear_cache()
        self._tts = tts

    def _frames(self, words: queue.Queue[str | None], stop_event: threading.Event):
        import mlx.core as mx

        from moshi_mlx.models import LmGen
        from moshi_mlx.models.tts import script_to_entries
        from moshi_mlx.utils.sampling import Sampler

        if self._tts is None:
            self._load()
        tts = self._tts
        machine = tts.machine
        state = machine.new_state([])
        markers = collections.deque()
        ended = False
        first_word = True
        last_word_step = 0
        lookahead_waited_at = -1

        def on_text(tokens):
            nonlocal last_word_step
            token = tokens[0].item()  # Moshi MLX 0.3.0 gives each batch item one text token.
            if not ended and not state.entries:
                # Empty input during a turn is a pause, not the model's EOS.
                token = machine.token_ids.pad
                state.remaining_padding = max(1, state.remaining_padding)
            output, consumed = machine.process(offset, state, token)
            tokens[:] = output
            if consumed:
                word, last_word_step = state.transcript[-1]
                markers.append((last_word_step, word))

        def on_audio(audio_tokens):
            for q, delay in enumerate(tts.lm.delays):
                if offset < delay + tts.delay_steps:
                    audio_tokens[:, q] = machine.token_ids.zero

        gen = LmGen(
            tts.lm,
            tts.max_gen_length,
            Sampler(tts.temp),
            Sampler(tts.temp),
            cfg_coef=1.0,
            on_text_hook=on_text,
            on_audio_hook=on_audio,
        )
        inputs = mx.zeros((1, 0), dtype=mx.int32)
        try:
            for offset in range(tts.max_gen_length):
                # Let already-consumed words reach the speaker before waiting for more input.
                wait = (
                    not state.entries
                    and not state.queued
                    and state.forced_padding <= 0
                    and (first_word or offset > last_word_step + tts.delay_steps + gen.max_delay + machine.max_padding)
                )
                while not ended and not stop_event.is_set():
                    try:
                        if wait:
                            word = words.get()
                        elif (not state.queued and state.forced_padding <= 0
                              and 0 < len(state.entries) <= machine.second_stream_ahead
                              and lookahead_waited_at != last_word_step):
                            # Give arriving words one codec frame to fill lookahead. A lone
                            # word must still play, and pending tokens/padding must always drain.
                            lookahead_waited_at = last_word_step
                            word = words.get(timeout=1 / tts.mimi.frame_rate)
                        else:
                            word = words.get_nowait()
                    except queue.Empty:
                        break
                    if word is None:
                        ended = True
                    else:
                        entries = script_to_entries(
                            tts.tokenizer,
                            machine.token_ids,
                            tts.mimi.frame_rate,
                            [word],
                            multi_speaker=first_word,
                            padding_between=0,
                        )
                        state.entries.extend(entries)
                        if entries:
                            first_word = False
                    wait = False
                if stop_event.is_set() or (ended and first_word):
                    break
                if state.end_step is not None and offset >= state.end_step + tts.delay_steps + tts.final_padding + gen.max_delay:
                    break
                gen.step(inputs, ct=self._condition, cross_attention_src=self._speaker)
                frame = gen.last_audio_tokens()
                if frame is None or (frame == machine.token_ids.zero).any():
                    continue
                pcm = tts.mimi.decode_step(frame[:, :, None]).astype(mx.float32)
                spoken_step = offset - gen.max_delay - tts.delay_steps
                ready = []
                while markers and markers[0][0] <= spoken_step:
                    ready.append(markers.popleft()[1])
                yield np.asarray(pcm).reshape(-1), " ".join(ready) or None
        finally:
            # LmGen and the state machine state are per turn. The model and codec are shared.
            for cache in (*tts.lm.transformer_cache, *tts.lm.depformer_cache):
                cache.reset()
            tts.mimi.reset_all()


class QwenTTSEngine(_WordStreamingTTS):
    """Word-input streaming Qwen3 CustomVoice with a fixed English speaker preset."""

    buffer_playout_start = True
    MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    PREDEFINED_VOICES = ("Ryan", "Aiden")

    def __init__(self, voice: str = "Aiden", *, speed: float = 1.15):
        if voice not in self.PREDEFINED_VOICES:
            raise ValueError(f"Unknown English Qwen voice {voice!r}. Choose Ryan or Aiden.")
        self.voice, self.speed = voice, speed
        self._model = None

    def _frames(self, words, stop_event):
        first = words.get()
        if first is None or stop_event.is_set():
            return
        if self._model is None:
            try:
                from qwen_word_stream import QwenWordModel
            except ImportError as exc:
                raise RuntimeError("Run with uv run --extra qwen duplex_voice_loop.py --tts qwen") from exc
            self._model = QwenWordModel(self.MODEL_ID)
        with contextlib.closing(self._model.stream_words(first, words, stop_event, self.voice)) as frames:
            for pcm, marker in frames:
                if stop_event.is_set():
                    break
                if not np.isfinite(pcm).all():
                    raise ValueError("Invalid Qwen audio packet")
                yield pcm, marker


class KokoroTTSEngine:
    """Optional Kokoro-ONNX 24 kHz CPU TTS backend."""

    VOICES_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin"

    def __init__(
        self,
        voice: str = "af_heart",
        *,
        speed: float = 1.05,
        cache_dir: Path | None = None,
    ) -> None:
        import urllib.request

        from huggingface_hub import hf_hub_download
        from kokoro_onnx import Kokoro

        self.voice = voice
        self.speed = float(speed)
        self.sample_rate = TTS_SAMPLE_RATE
        cdir = cache_dir or (Path.home() / ".cache" / "duplex-voice-loop" / "kokoro")
        cdir.mkdir(parents=True, exist_ok=True)
        model_path = hf_hub_download(
            "onnx-community/Kokoro-82M-v1.0-ONNX",
            "onnx/model.onnx",
            local_dir=str(cdir),
        )
        voices_path = cdir / "voices-v1.0.bin"
        if not voices_path.exists():
            tmp_path = cdir / "voices-v1.0.bin.part"
            urllib.request.urlretrieve(self.VOICES_URL, tmp_path)
            tmp_path.replace(voices_path)
        self._kokoro = Kokoro(model_path, str(voices_path))

    def stream_chunks(
        self,
        text: str,
        *,
        voice: str | None = None,
        stop_event: threading.Event | None = None,
    ):
        clean = clean_for_tts(text)
        if not clean or (stop_event is not None and stop_event.is_set()):
            return
        wav, _sr = self._kokoro.create(clean, voice=voice or self.voice, speed=self.speed, lang="en-us")
        arr = _apply_edge_fade(np.clip(np.asarray(wav, dtype=np.float32).reshape(-1), -0.98, 0.98))
        if arr.size > 0:
            yield arr


def default_tts_backend() -> str:
    return "kyutai" if platform.system() == "Darwin" and platform.machine() == "arm64" else "phonon"


def create_tts_engine(
    backend: str | None = None, *, voice: str | None = None, speed: float = 1.15, kyutai_quantize: bool = True,
    kyutai_codebooks: int = 24,
) -> Any | None:
    b = (default_tts_backend() if backend is None else backend).strip().lower()
    if b == "qwen":
        return QwenTTSEngine(voice=voice or "Aiden", speed=speed)
    if b == "none":
        return None
    if b == "phonon":
        return PhononTTSEngine(voice=voice or "Hadley", speed=speed)
    if b == "pocket":
        return PocketTTSEngine(voice=voice or "alba", speed=speed)
    if b == "kokoro":
        return KokoroTTSEngine(voice=voice or "af_heart", speed=speed)
    if b == "kyutai":
        return KyutaiMLXTTSEngine(voice=voice or KyutaiMLXTTSEngine.PREDEFINED_VOICES[0], speed=speed,
                                  quantize=kyutai_quantize, n_q=kyutai_codebooks)
    raise ValueError(f"Unsupported TTS backend {backend!r}; expected 'phonon', 'pocket', 'kokoro', 'kyutai', 'qwen', or 'none'")


def _resample_linear(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if wav.size == 0 or src_sr == dst_sr:
        return wav.astype(np.float32, copy=False)
    n_dst = max(1, round(wav.size * dst_sr / float(src_sr)))
    x = np.linspace(0.0, float(wav.size), n_dst, endpoint=False, dtype=np.float32)
    return np.interp(x, np.arange(wav.size, dtype=np.float32), wav).astype(np.float32)


class _WordTurn(queue.Queue[str | None]):
    """Keep enough upcoming text to recognize a brief acknowledgment at playback."""

    def __init__(self) -> None:
        super().__init__()
        self.brief_text = ""
        self.caller_recent_at_start: bool | None = None

    def append_word(self, word: str) -> None:
        if len(self.brief_text.split()) <= 5:
            self.brief_text = (self.brief_text + " " + word).strip()
        self.put(word)


class _WordMarker(NamedTuple):
    word: str
    turn: _WordTurn


class FullDuplexAudioEngine:
    """Continuous Mac full-duplex audio I/O with optional WebRTC AEC3 and bounded pre-buffer pacing."""

    def __init__(
        self,
        *,
        tts_engine: Any | None = None,
        use_aec: bool = True,
        auto_gain_control: bool = False,
        record_path: Path | None = None,
        max_prebuffer_s: float | None = None,
        trace_speech: bool = False,
    ) -> None:
        self.tts_engine = tts_engine
        self.tts_sr = int(getattr(tts_engine, "sample_rate", TTS_SAMPLE_RATE)) if tts_engine else TTS_SAMPLE_RATE
        self.use_aec = use_aec
        self.auto_gain_control = bool(auto_gain_control)
        self.record_path = record_path
        self._speech_events = queue.SimpleQueue() if trace_speech else None
        self.max_prebuffer_s = max_prebuffer_s if (max_prebuffer_s is not None and max_prebuffer_s > 0.0) else None
        self._max_prebuffer_samples = (
            max(self.tts_sr // 10, round(self.max_prebuffer_s * self.tts_sr))
            if self.max_prebuffer_s is not None
            else 0
        )
        self.output_underflows = 0
        self.last_interrupt_cut_s = 0.0

        self._apm: Any | None = None
        self._apm_lock = threading.Lock()
        self._mic_chunks: queue.Queue[np.ndarray] = queue.Queue(maxsize=256)
        self._out_lock = threading.Lock()
        self._out_space_cv = threading.Condition(self._out_lock)
        # A text marker on the first chunk follows each clause to the playback cursor.
        self._out_ring: collections.deque[tuple[np.ndarray, str | _WordMarker | None]] = collections.deque()
        self._out_buffered_samples = 0

        self._tts_queue: queue.Queue[tuple[int, str | _WordTurn]] = queue.Queue()
        self._word_turn: _WordTurn | None = None
        self._sentence_timer: threading.Timer | None = None
        self._playback_until = 0.0
        self._audio_gen = 0
        self._stop_tts_event = threading.Event()
        self._closed = threading.Event()
        self._tts_thread: threading.Thread | None = None
        self._in_stream: Any | None = None
        self._out_stream: Any | None = None
        self._rec_mic: list[np.ndarray] = []
        self._rec_spk: list[np.ndarray] = []
        self._playback_protected = True
        self._last_caller_t = float("-inf")
        self._turn_started_t = 0.0
        self._last_playback_t = 0.0
        self._played_words: collections.deque[str] = collections.deque(maxlen=40)

        if use_aec:
            try:
                from livekit import rtc

                self._apm = rtc.AudioProcessingModule(
                    echo_cancellation=True,
                    noise_suppression=True,
                    high_pass_filter=True,
                    auto_gain_control=self.auto_gain_control,
                )
            except Exception:  # noqa: BLE001
                self._apm = None

    @property
    def aec_active(self) -> bool:
        return self._apm is not None

    @property
    def active_words(self) -> list[str]:
        with self._out_lock:
            return list(self._played_words) if time.perf_counter() - self._last_playback_t <= 1.2 else []

    @property
    def buffered_seconds(self) -> float:
        with self._out_lock:
            return self._out_buffered_samples / float(self.tts_sr)

    @property
    def is_speaking(self) -> bool:
        with self._out_lock:
            return self._out_buffered_samples > 0

    @property
    def is_playing(self) -> bool:
        """Samples already handed to the device can outlive the model turn and output ring."""
        with self._out_lock:
            return time.perf_counter() < self._playback_until

    @property
    def is_speaking_non_backchannel(self) -> bool:
        with self._out_lock:
            return self._interruptible_locked()

    def _interruptible_locked(self) -> bool:
        # A marker at the head belongs to a clause the caller hasn't heard yet.
        return bool(self._out_ring) and self._out_ring[0][1] is None and not self._playback_protected

    def note_caller_speech(self, when: float) -> None:
        with self._out_lock:
            self._last_caller_t = when

    @property
    def current_turn_played_s(self) -> float:
        with self._out_lock:
            if not self._out_buffered_samples or self._turn_started_t <= 0.0:
                return 0.0
            return max(0.0, time.perf_counter() - self._turn_started_t)

    @property
    def seconds_since_playback(self) -> float:
        with self._out_lock:
            if self._out_buffered_samples > 0:
                return 0.0
            if self._last_playback_t <= 0.0:
                return 999.0
            return max(0.0, time.perf_counter() - self._last_playback_t)

    def start(self) -> None:
        import sounddevice as sd

        if self.tts_engine is not None:
            ready: Future[None] = Future()
            self._tts_thread = threading.Thread(target=self._warm_and_serve, args=(ready,), name="duplex-tts", daemon=True)
            self._tts_thread.start()
            ready.result()

        # 10 ms frames align natively with WebRTC APM (160 samples @ 16 kHz, 240 samples @ 24 kHz).
        mic_block = MIC_SAMPLE_RATE // 100
        out_block = self.tts_sr // 100

        self._out_stream = sd.OutputStream(
            samplerate=self.tts_sr,
            channels=1,
            dtype="float32",
            blocksize=out_block,
            callback=self._output_callback,
        )
        self._in_stream = sd.InputStream(
            samplerate=MIC_SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=mic_block,
            callback=self._input_callback,
        )
        if self._apm is not None:
            delay_ms = round(1000 * (self._in_stream.latency + self._out_stream.latency))
            self._apm.set_stream_delay_ms(max(0, delay_ms))
        self._out_stream.start()
        self._in_stream.start()

    def _warm_and_serve(self, ready: Future[None]) -> None:
        # MLX model tensors and caches belong to the thread that will serve the call.
        try:
            audible = False
            for chunk in self.tts_engine.stream_chunks("Hello.", stop_event=self._stop_tts_event):
                if not np.all(np.isfinite(chunk)):
                    raise ValueError("TTS warmup produced non-finite audio")
                if np.any(chunk):
                    audible = True
            if not audible:
                raise ValueError("TTS warmup produced no audible samples")
        except BaseException as exc:
            ready.set_exception(exc)
            return
        ready.set_result(None)
        self._tts_worker()

    def stop(self) -> None:
        self._closed.set()
        self.interrupt()
        self._tts_queue.put((-1, ""))
        with self._out_lock:
            self._out_space_cv.notify_all()
        if self._in_stream is not None:
            with contextlib.suppress(Exception):
                self._in_stream.stop()
                self._in_stream.close()
        if self._out_stream is not None:
            with contextlib.suppress(Exception):
                self._out_stream.stop()
                self._out_stream.close()
        if self._tts_thread is not None:
            self._tts_thread.join(timeout=2.0)
        if self.record_path is not None and (self._rec_mic or self._rec_spk):
            self._write_recording(self.record_path)

    def enqueue_speech(self, text: str) -> None:
        if self.tts_engine is None or not text.strip():
            return
        with self._out_lock:
            self._trace_speech("tts_clause", text)
            self._tts_queue.put((self._audio_gen, text))

    def enqueue_word(self, word: str) -> None:
        if self.tts_engine is None or not word.strip():
            return
        with self._out_lock:
            if self._word_turn is None:
                self._word_turn = _WordTurn()
                self._tts_queue.put((self._audio_gen, self._word_turn))
            self._word_turn.append_word(word)
            self._trace_speech("tts_word", word)

    def _trace_speech(self, event: str, text: str = "") -> None:
        if self._speech_events is not None:
            self._speech_events.put((time.perf_counter(), event, text))

    def drain_speech_events(self):
        while self._speech_events is not None:
            try:
                yield self._speech_events.get_nowait()
            except queue.Empty:
                return

    def end_speech_turn(self) -> None:
        with self._out_lock:
            self._end_word_turn_locked()

    def update_sentence_deadline(self, ends_sentence: bool) -> None:
        # A tool-call decode can block the dialogue thread for several seconds.
        with self._out_lock:
            if self._sentence_timer is not None:
                self._sentence_timer.cancel()
                self._sentence_timer = None
            if ends_sentence and self._word_turn is not None:
                self._sentence_timer = threading.Timer(0.30, self._finish_idle_sentence)
                self._sentence_timer.daemon = True
                self._sentence_timer.start()

    def _finish_idle_sentence(self) -> None:
        with self._out_lock:
            if self._sentence_timer is threading.current_thread():
                self._end_word_turn_locked()

    def _end_word_turn_locked(self) -> None:
        if self._sentence_timer is not None:
            self._sentence_timer.cancel()
            self._sentence_timer = None
        if self._word_turn is not None:
            self._trace_speech("tts_end_turn")
            self._word_turn.put(None)
            self._word_turn = None

    def cancel(self) -> bool:
        """Immediately invalidate current and queued audio, waking a worker waiting for text."""
        return self.interrupt()

    def interrupt(self, *, grace_ms: int = 0) -> bool:
        """Cancel synthesis now. For barge-in, retain only the audible clause's buffered tail."""
        with self._out_lock:
            if grace_ms and not self._interruptible_locked():
                return False
            prev_buffered = self._out_buffered_samples
            remaining = self.tts_sr * grace_ms // 1000
            tail = []
            while remaining > 0 and self._out_ring:
                chunk, new_clause = self._out_ring.popleft()
                if new_clause is not None:
                    break
                take = min(remaining, chunk.size)
                tail.append(chunk[:take])
                remaining -= take
            self._audio_gen += 1
            self._playback_until = 0.0
            self._out_ring.clear()
            self._out_buffered_samples = 0
            if tail:
                pcm = _apply_edge_fade(np.concatenate(tail), self.tts_sr, fade_in=False)
                self._out_ring.append((pcm, None))
                self._out_buffered_samples = pcm.size
            self.last_interrupt_cut_s = max(0, prev_buffered - self._out_buffered_samples) / float(self.tts_sr)
            self._playback_protected = True
            self._turn_started_t = 0.0
            self._stop_tts_event.set()
            self._end_word_turn_locked()
            while True:
                try:
                    self._tts_queue.get_nowait()
                except queue.Empty:
                    break
            self._out_space_cv.notify_all()
            return True

    def drain_mic_16k(self) -> np.ndarray:
        chunks: list[np.ndarray] = []
        while True:
            try:
                chunks.append(self._mic_chunks.get_nowait())
            except queue.Empty:
                break
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks, axis=0)

    def _tts_worker(self) -> None:
        while not self._closed.is_set():
            gen, request = self._tts_queue.get()
            if gen < 0 or self._closed.is_set():
                break
            with self._out_lock:
                if gen != self._audio_gen:
                    continue
                self._stop_tts_event.clear()
            try:
                turn = request if isinstance(request, _WordTurn) else None
                if turn is not None:
                    chunks = self.tts_engine.stream_turn(turn, self._stop_tts_event)
                else:
                    chunks = self._clause_chunks(request)
                with contextlib.closing(chunks):
                    self._buffer_tts_chunks(gen, chunks, turn)
            except Exception:
                logging.getLogger(__name__).exception("Speech synthesis failed")

    def _clause_chunks(self, text: str):
        marker = text
        for chunk in self.tts_engine.stream_chunks(text, stop_event=self._stop_tts_event):
            if chunk.size:
                yield chunk, marker
                marker = None

    def _buffer_tts_chunks(
        self, gen: int, chunks: Iterable[tuple[np.ndarray, str | None]], turn: _WordTurn | None
    ) -> None:
        first_chunk = True
        for chunk, marker in chunks:
            arr = chunk.astype(np.float32, copy=False)
            if first_chunk:
                arr = _apply_edge_fade(arr, sr=self.tts_sr, fade_in=True, fade_out=False)
                first_chunk = False
            with self._out_lock:
                while (
                    self._max_prebuffer_samples > 0
                    and self._out_buffered_samples >= self._max_prebuffer_samples
                    and gen == self._audio_gen
                    and not self._closed.is_set()
                ):
                    self._out_space_cv.wait()
                if gen != self._audio_gen or self._closed.is_set():
                    break
                self._out_ring.append((arr, _WordMarker(marker, turn) if marker and turn is not None else marker))
                self._out_buffered_samples += arr.size

    def _process_apm_10ms(self, frame: np.ndarray, *, reverse: bool) -> np.ndarray:
        if self._apm is None:
            return frame
        from livekit import rtc

        sr = self.tts_sr if (reverse and frame.size == self.tts_sr // 100) else MIC_SAMPLE_RATE
        pcm16 = (np.clip(frame, -1.0, 1.0) * 32767.0).astype(np.int16)
        af = rtc.AudioFrame(
            data=pcm16.tobytes(),
            sample_rate=sr,
            num_channels=1,
            samples_per_channel=pcm16.size,
        )
        with self._apm_lock:
            if reverse:
                self._apm.process_reverse_stream(af)
                return frame
            self._apm.process_stream(af)
        return np.frombuffer(af.data, dtype=np.int16).astype(np.float32) / 32768.0

    def _output_callback(self, outdata: np.ndarray, frames: int, _time_info: Any, status: Any) -> None:
        if status.output_underflow:
            self.output_underflows += 1
        buf = np.zeros(frames, dtype=np.float32)
        written = 0
        with self._out_lock:
            while written < frames and self._out_ring:
                head, marker = self._out_ring[0]
                if marker is not None:
                    now = time.perf_counter()
                    recent = now - self._last_caller_t <= CALLER_CONTINUATION_S
                    if isinstance(marker, _WordMarker):
                        turn = marker.turn
                        if turn.caller_recent_at_start is None:
                            turn.caller_recent_at_start = recent
                        recent = turn.caller_recent_at_start
                        phrase, word = turn.brief_text, marker.word
                    else:
                        phrase = word = marker
                    self._playback_protected = is_short_backchannel(phrase) or (
                        recent and " ".join(norm_words(phrase)) in _LISTENING_PHRASES
                    )
                    if now - self._last_playback_t > 1.2:
                        self._played_words.clear()
                    self._played_words.extend(norm_words(word))
                    self._trace_speech("playback_marker", word)
                take = min(frames - written, head.size)
                buf[written : written + take] = head[:take]
                written += take
                self._out_buffered_samples -= take
                if take == head.size:
                    self._out_ring.popleft()
                else:
                    self._out_ring[0] = (head[take:], None)
            if written > 0:
                self._last_playback_t = time.perf_counter()
                latency = max(0.0, _time_info.outputBufferDacTime - _time_info.currentTime) if _time_info is not None else 0.0
                self._playback_until = self._last_playback_t + latency + written / self.tts_sr
                if self._turn_started_t == 0.0:
                    self._turn_started_t = self._last_playback_t
            else:
                self._turn_started_t = 0.0
            if self._max_prebuffer_samples > 0 and self._out_buffered_samples < self._max_prebuffer_samples:
                self._out_space_cv.notify_all()
        outdata[:, 0] = buf
        # Feed every 10 ms output frame continuously to WebRTC AEC3 at native sample rate (24 kHz -> no linear aliasing).
        if self._apm is not None:
            if self.tts_sr in (16000, 24000, 32000, 48000) and buf.size == self.tts_sr // 100:
                with contextlib.suppress(Exception):
                    self._process_apm_10ms(buf, reverse=True)
            else:
                rev16 = _resample_linear(buf, self.tts_sr, MIC_SAMPLE_RATE)
                if rev16.size == MIC_SAMPLE_RATE // 100:
                    with contextlib.suppress(Exception):
                        self._process_apm_10ms(rev16, reverse=True)
        if self.record_path is not None:
            self._rec_spk.append(_resample_linear(buf, self.tts_sr, MIC_SAMPLE_RATE))

    def _input_callback(self, indata: np.ndarray, frames: int, _time_info: Any, _status: Any) -> None:
        del frames
        chunk = indata[:, 0].copy()
        if self._apm is not None and chunk.size == MIC_SAMPLE_RATE // 100:
            with contextlib.suppress(Exception):
                chunk = self._process_apm_10ms(chunk, reverse=False)
        if self.record_path is not None:
            self._rec_mic.append(chunk)
        with contextlib.suppress(queue.Full):
            self._mic_chunks.put_nowait(chunk)

    def _write_recording(self, path: Path) -> None:
        import soundfile as sf

        mic = np.concatenate(self._rec_mic) if self._rec_mic else np.zeros(1, dtype=np.float32)
        spk = np.concatenate(self._rec_spk) if self._rec_spk else np.zeros(1, dtype=np.float32)
        n = max(mic.size, spk.size)
        stereo = np.zeros((n, 2), dtype=np.float32)
        stereo[: mic.size, 0] = np.clip(mic, -0.98, 0.98)
        stereo[: spk.size, 1] = np.clip(spk, -0.98, 0.98)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), stereo, MIC_SAMPLE_RATE)


__all__ = [
    "FullDuplexAudioEngine",
    "KokoroTTSEngine",
    "MIC_SAMPLE_RATE",
    "PhononTTSEngine",
    "PocketTTSEngine",
    "QwenTTSEngine",
    "SHORT_BACKCHANNELS",
    "SpeechClauseBuffer",
    "TTS_SAMPLE_RATE",
    "KyutaiMLXTTSEngine",
    "WordStreamBuffer",
    "clean_for_tts",
    "create_tts_engine",
    "default_tts_backend",
    "is_likely_self_echo",
    "is_short_backchannel",
    "norm_words",
]
