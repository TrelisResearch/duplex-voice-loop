"""Full-duplex Mac audio engine: continuous 16 kHz mic + WebRTC AEC3 + streaming Phonon / PocketTTS / Kokoro.

Designed for 80 ms (12.5 Hz) real-time operation on Apple Silicon:
- Persistent `sounddevice` mic (16 kHz) and speaker (24 kHz) streams
- Optional WebRTC AEC3 + noise suppression via `livekit.rtc.AudioProcessingModule` (native 24 kHz reverse reference)
- Streaming Gradium Phonon-31m-en (`ptts`, default) and optional PocketTTS / Kokoro / VibeVoice
- On barge-in, discard queued clauses and fade out up to 150 ms of the current clause
"""

from __future__ import annotations

import collections
import contextlib
import itertools
import logging
import queue
import re
import threading
import time
import warnings
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import numpy as np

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
        return not _ABBREV_END_RE.search(clean)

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
            if bool(sep) or is_short_backchannel(cand):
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
            self.drop_on_timeout = is_likely_self_echo(delta, words, caller_recently_spoke=recent)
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


class VibeVoiceTTSEngine:
    """Stream 4-bit MLX VibeVoice audio for each ready clause on the TTS worker."""

    def __init__(self, voice: str = "en-Emma_woman", *, speed: float = 1.15) -> None:
        try:
            from mlx_audio.tts.utils import load_model
        except ImportError as exc:
            raise ImportError("Start VibeVoice with 'uv run --extra vibevoice duplex_voice_loop.py --tts vibevoice'.") from exc
        # MLX has thread-local streams. Construct all model tensors on the synthesis worker.
        self._load_model = load_model
        self.model = None
        self.sample_rate = TTS_SAMPLE_RATE
        self.voice = voice
        self.speed = speed

    def stream_chunks(self, text: str, *, voice: str | None = None, stop_event: threading.Event | None = None):
        clean = clean_for_tts(text)
        if not clean:
            return
        if self.model is None:
            model = self._load_model("mlx-community/VibeVoice-Realtime-0.5B-4bit")
            if model.sample_rate != self.sample_rate:
                raise ValueError(f"Unexpected VibeVoice sample rate {model.sample_rate}")
            self.model = model
        results = self.model.generate(text=clean, voice=voice or self.voice, stream=True, streaming_interval=0.16)
        with contextlib.closing(results):
            samples = (np.asarray(result.audio, dtype=np.float32).reshape(-1) for result in results)
            output = _tempo_chunks(samples, self.sample_rate, self.speed)
            while stop_event is None or not stop_event.is_set():
                chunk = next(output, None)
                if chunk is None:
                    break
                if chunk.size and (stop_event is None or not stop_event.is_set()):
                    yield np.clip(chunk, -0.98, 0.98)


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


def create_tts_engine(backend: str = "phonon", *, voice: str | None = None, speed: float = 1.15) -> Any | None:
    b = backend.strip().lower()
    if b == "none":
        return None
    if b == "phonon":
        return PhononTTSEngine(voice=voice or "Hadley", speed=speed)
    if b == "pocket":
        return PocketTTSEngine(voice=voice or "alba", speed=speed)
    if b == "kokoro":
        return KokoroTTSEngine(voice=voice or "af_heart", speed=speed)
    if b == "vibevoice":
        return VibeVoiceTTSEngine(voice=voice or "en-Emma_woman", speed=speed)
    raise ValueError(f"Unsupported TTS backend {backend!r}; expected 'phonon', 'pocket', 'kokoro', 'vibevoice', or 'none'")


def _resample_linear(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if wav.size == 0 or src_sr == dst_sr:
        return wav.astype(np.float32, copy=False)
    n_dst = max(1, round(wav.size * dst_sr / float(src_sr)))
    x = np.linspace(0.0, float(wav.size), n_dst, endpoint=False, dtype=np.float32)
    return np.interp(x, np.arange(wav.size, dtype=np.float32), wav).astype(np.float32)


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
    ) -> None:
        self.tts_engine = tts_engine
        self.tts_sr = int(getattr(tts_engine, "sample_rate", TTS_SAMPLE_RATE)) if tts_engine else TTS_SAMPLE_RATE
        self.use_aec = use_aec
        self.auto_gain_control = bool(auto_gain_control)
        self.record_path = record_path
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
        self._out_ring: collections.deque[tuple[np.ndarray, str | None]] = collections.deque()
        self._out_buffered_samples = 0

        self._tts_queue: queue.Queue[tuple[int, str]] = queue.Queue()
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
            self._tts_queue.put((self._audio_gen, text))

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
            gen, text = self._tts_queue.get()
            if gen < 0 or self._closed.is_set():
                break
            with self._out_lock:
                if gen != self._audio_gen:
                    continue
                self._stop_tts_event.clear()
            try:
                first_chunk = True
                for chunk in self.tts_engine.stream_chunks(text, stop_event=self._stop_tts_event):
                    arr = chunk.astype(np.float32, copy=False)
                    if not arr.size:
                        continue
                    marker = text if first_chunk else None
                    if first_chunk:
                        arr = _apply_edge_fade(arr, sr=self.tts_sr, fade_in=True, fade_out=False)
                        first_chunk = False
                    with self._out_lock:
                        while (
                            self._max_prebuffer_samples > 0
                            and self._out_buffered_samples >= self._max_prebuffer_samples
                            and gen == self._audio_gen
                            and not self._closed.is_set()
                            and not self._stop_tts_event.is_set()
                        ):
                            self._out_space_cv.wait(timeout=0.05)
                        if gen != self._audio_gen or self._closed.is_set():
                            break
                        self._out_ring.append((arr, marker))
                        self._out_buffered_samples += arr.size
            except Exception:
                logging.getLogger(__name__).exception("Speech synthesis failed")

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
                    words = norm_words(marker)
                    self._playback_protected = is_short_backchannel(marker) or (
                        now - self._last_caller_t <= CALLER_CONTINUATION_S and " ".join(words) in _LISTENING_PHRASES
                    )
                    if now - self._last_playback_t > 1.2:
                        self._played_words.clear()
                    self._played_words.extend(words)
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
    "SHORT_BACKCHANNELS",
    "SpeechClauseBuffer",
    "TTS_SAMPLE_RATE",
    "VibeVoiceTTSEngine",
    "clean_for_tts",
    "create_tts_engine",
    "is_likely_self_echo",
    "is_short_backchannel",
    "norm_words",
]
