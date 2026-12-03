"""Full-duplex 80 ms on-device voice agent loop for Apple Silicon (4-bit MLX + PyTorch MPS).

Runs Duplex-Text-1 on its native 12.5 Hz (80 ms) frame clock with:
- Continuous 16 kHz microphone capture + WebRTC AEC3 (`livekit`)
- Streaming ASR (`nemotron` 320 ms / 80 ms or `moonshine` CPU)
- Native 4-bit MLX (`--backend mlx`) or PyTorch MPS BF16 (`--backend mps`)
- Incremental Kyutai TTS 1.6B on Apple Silicon, with Phonon, PocketTTS and Kokoro CPU options
- Non-blocking asynchronous local tools (`tools.py`) with stale-call cancellation

Examples:
    uv run duplex_voice_loop.py --backend mlx
    uv run duplex_voice_loop.py --backend mps
    uv run duplex_voice_loop.py --backend mlx --text-test "Can you check order NW4821?"
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import datetime
import json
import os
import platform
import queue
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from audio_io import (
    BARGE_IN_GRACE_MS,
    INTERRUPT_WORDS,
    FullDuplexAudioEngine,
    PlaybackEchoFilter,
    SpeechClauseBuffer,
    WordStreamBuffer,
    create_tts_engine,
    default_tts_backend,
    norm_words,
)
from duplex_inference import (
    FRAME_HZ,
    FRAME_S,
    RECOMMENDED_SPOKEN_SAMPLING,
    ToolResponse,
    pace_text_to_frames,
    render_events,
)
from tools import ToolRegistry, build_default_tools, format_tool_call_brief


def _default_backend() -> str:
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            import mlx.core  # noqa: F401

            return "mlx"
        except ImportError:
            pass
    return "mps"


def _default_asr_device() -> str:
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        import torch

        if torch.backends.mps.is_available():
            return "mps"
    return "cpu"


def _load_soul_prompt(path: Path) -> str:
    if path.exists():
        text = path.read_text(encoding="utf-8").strip()
        if text:
            return text
    return (
        "You are a concise, helpful full-duplex voice assistant running locally on a Mac. "
        "Speak naturally in plain spoken English. Use tools when needed and only call end_call after goodbye."
    )


def _load_duplex_backend(
    backend: str,
    model_repo_or_dir: str,
    *,
    variant: str | None,
    device: str,
    dtype_name: str,
    quantize_bits: int | None,
    token: str | None,
) -> tuple[Any, str]:
    b = backend.strip().lower()
    if b == "mlx":
        from duplex_mlx import MLXDuplexText1

        eff_variant = variant or "mlx-4bit"
        model = MLXDuplexText1.from_pretrained(
            model_repo_or_dir,
            variant=eff_variant,
            quantize_bits=quantize_bits,
            token=token,
        )
        # Warm up Metal shaders on a tiny 2-tick dummy streamer.
        st = model.new_streamer("You are a helpful assistant.")
        st.step([], force_emit=False, temperature=0.0)
        st.step([], force_emit=True, temperature=0.0)
        return model, f"mlx ({eff_variant})"
    if b in {"mps", "torch", "pytorch"}:
        from duplex_mps import load_mps_duplex_model

        model, resolved_dev = load_mps_duplex_model(
            model_repo_or_dir,
            device=device,
            dtype_name=dtype_name,
            token=token,
            warmup=True,
        )
        return model, f"pytorch-{resolved_dev} ({dtype_name})"
    raise ValueError(f"Unsupported backend {backend!r}; expected 'mlx' or 'mps'")


def _tokenize_asr_delta(text_delta: str, tokenizer: Any) -> list[int]:
    piece = text_delta.replace("\n", " ")
    if not piece.strip():
        return []
    return [int(t) for t in tokenizer.encode(piece, add_special_tokens=False)]


class _LiveTranscript:
    """Keep unfinished words per speaker while the two token streams overlap."""

    def __init__(self, on_display: Any | None = None) -> None:
        self.pending: dict[str, tuple[str, int]] = {}
        self.last_speaker = ""
        self._on_display = on_display

    def write(self, speaker: str, piece: str, frame: int, *, flush: bool = False) -> None:
        prefix, _ = self.pending.pop(speaker, ("", frame))
        text = prefix + piece
        if not flush and (tail := re.search(r"\S+$", text)) and not text.endswith((".", "!", "?")):
            self.pending[speaker] = (tail.group(), frame)
            text = text[:tail.start()]
        if not text:
            return
        if speaker != self.last_speaker:
            if not text.strip():
                return
            self.end_line()
            print(f"[{frame * FRAME_S:5.1f}s] {speaker}: ", end="")
            self.last_speaker = speaker
            text = text.lstrip()
        print(text, end="", flush=True)
        if self._on_display is not None:
            self._on_display(speaker, text, frame)

    def flush_idle_caller(self, frame: int) -> None:
        pending = self.pending.get("You")
        if pending and frame - pending[1] >= 4:
            self.write("You", "", pending[1], flush=True)

    def end_line(self) -> None:
        if self.last_speaker:
            print(flush=True)
            self.last_speaker = ""


def run_text_test(
    model: Any,
    *,
    backend_label: str,
    system_prompt: str,
    prompt_text: str,
    registry: ToolRegistry | None,
    temperature: float,
    emit_bias: float,
    max_seconds: float = 16.0,
) -> None:
    """Offline 80 ms benchmark mode (no mic/speaker needed) to verify latency and tool calls."""
    tools = registry.schemas() if registry is not None else None
    streamer = model.new_streamer(system_prompt, tools=tools)
    partner_by_f, end_f = pace_text_to_frames(prompt_text.strip(), model.tokenizer, start_frame=2)
    total_frames = min(round(max_seconds * FRAME_HZ), end_f + round(8.0 * FRAME_HZ))

    events_a: list[tuple[int, int]] = []
    events_b: list[tuple[int, int]] = []
    pending_res: dict[int, list[ToolResponse]] = {}
    step_ms: list[float] = []

    print(f"\n[text-test] backend={backend_label} | frames={total_frames} | prompt={prompt_text!r}\n", flush=True)
    samp_kw = {**(RECOMMENDED_SPOKEN_SAMPLING if tools else {"top_p": 0.95}), "temperature": temperature}
    for f in range(total_frames):
        p_toks = list(partner_by_f.get(f, ()))
        for pt in p_toks:
            events_b.append((f, pt))
        due = pending_res.pop(f, [])
        t0 = time.perf_counter()
        out = streamer.step(
            p_toks,
            tool_responses=due,
            emit_bias=emit_bias,
            **samp_kw,
        )
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        if out.tool_calls:
            for tc in out.tool_calls:
                print(f"  [{f * FRAME_S:5.1f}s] Tool -> {format_tool_call_brief(tc.name, tc.arguments)}", flush=True)
                if registry is not None and tc.name != "end_call":
                    res = registry.execute(tc.name, tc.arguments)
                    print(f"  [{(f + 4) * FRAME_S:5.1f}s] Tool <- {json.dumps(res)}", flush=True)
                    pending_res.setdefault(f + 4, []).append(ToolResponse(content=res, call_id=tc.call_id))
        elif out.emitted_token is not None:
            events_a.append((f, out.emitted_token))

    tx = render_events(events_a, events_b, model.tokenizer, "Agent", "Caller")
    arr = np.asarray(step_ms, dtype=np.float64)
    mean_ms = float(arr.mean()) if arr.size else 0.0
    p90_ms = float(np.percentile(arr, 90)) if arr.size else 0.0
    print("\n--- 80 ms Transcript ---")
    print(tx)
    print(
        f"\n[telemetry] mean={mean_ms:.1f} ms/tick | p90={p90_ms:.1f} ms/tick | "
        f"headroom={80.0 / max(mean_ms, 1e-3):.2f}x real-time (80 ms budget)",
        flush=True,
    )


def run_live_voice_loop(
    model: Any,
    *,
    backend_label: str,
    system_prompt: str,
    registry: ToolRegistry | None,
    asr_backend: str,
    asr_device: str,
    asr_lookahead: int,
    asr_language: str = "en-GB",
    tts_backend: str | None = None,
    voice: str | None = None,
    use_aec: bool = True,
    auto_gain_control: bool = False,
    record_path: Path | None = None,
    temperature: float = 0.7,
    emit_bias: float = 0.0,
    token: str | None = None,
    tts_speed: float = 1.15,
    kyutai_quantize: bool = True,
    kyutai_codebooks: int = 24,
    max_prebuffer_s: float | None = 0.40,
    timing_log_path: Path | None = None,
    debug: bool = False,
) -> None:
    """Run the live 12.5 Hz (80 ms) full-duplex Mac voice loop until Ctrl-C or end_call."""
    from streaming_asr import load_streaming_asr

    print(
        f"[init] Loading streaming ASR ({asr_backend}, device={asr_device}, lookahead={asr_lookahead}, lang={asr_language})...",
        flush=True,
    )
    asr = load_streaming_asr(
        asr_backend,
        device=asr_device,
        lookahead=asr_lookahead,
        language=asr_language,
        token=token,
    )
    print("[init] Warming ASR on a disposable stream...", flush=True)
    asr.feed_audio(np.zeros(16000, dtype=np.float32))
    asr.reset()
    if tts_backend is None:
        tts_backend = default_tts_backend()
    print(f"[init] Loading TTS ({tts_backend}, voice={voice or 'default'}, speed={tts_speed:g}x)...", flush=True)
    tts = create_tts_engine(tts_backend, voice=voice, speed=tts_speed, kyutai_quantize=kyutai_quantize,
                            kyutai_codebooks=kyutai_codebooks)
    if debug and tts is not None:
        print(f"[debug] Selected voice: {tts.voice}", flush=True)
    audio = FullDuplexAudioEngine(
        tts_engine=tts,
        use_aec=use_aec,
        auto_gain_control=auto_gain_control,
        record_path=record_path,
        max_prebuffer_s=max_prebuffer_s,
        trace_speech=debug,
    )

    tools = registry.schemas() if registry is not None else None
    streamer = model.new_streamer(system_prompt, tools=tools)
    word_streaming = getattr(tts, "supports_word_streaming", False)
    if word_streaming:
        speech_buf = WordStreamBuffer(language="fr" if tts_backend == "kyutai" and asr_language.lower().startswith("fr") else "en")
    else:
        speech_buf = SpeechClauseBuffer()

    def finish_speech_turn() -> None:
        if isinstance(speech_buf, WordStreamBuffer):
            for word in speech_buf.flush():
                audio.enqueue_word(word)
            audio.end_speech_turn()
        else:
            tail = speech_buf.pop_ready(force=True)
            if tail:
                audio.enqueue_speech(tail)
    samp_kw = {**(RECOMMENDED_SPOKEN_SAMPLING if tools else {"top_p": 0.95}), "temperature": temperature}

    completed_tools: queue.Queue[ToolResponse] = queue.Queue()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="duplex-tool")

    def _run_tool_bg(name: str, arguments: dict[str, Any], call_id: str | None) -> None:
        if registry is None:
            return
        res = registry.execute(name, arguments)
        completed_tools.put(ToolResponse(content=res, call_id=call_id))

    print("[init] Preparing playback and microphone...", flush=True)
    timing_file = None
    try:
        if timing_log_path is not None:
            timing_log_path.parent.mkdir(parents=True, exist_ok=True)
            timing_file = timing_log_path.open("w", encoding="utf-8", buffering=1)
        audio.start()
    except BaseException:
        if timing_file is not None:
            timing_file.close()
        audio.stop()
        executor.shutdown(wait=False)
        raise
    print("\n============================================================")
    print(f"  duplex-voice-loop | {backend_label}")
    print(
        f"  ASR: {asr_backend} (lookahead={asr_lookahead}, lang={asr_language}) | TTS: {tts_backend} | "
        f"AEC3: {audio.aec_active} (agc={auto_gain_control}) | Prebuffer cap: {f'{max_prebuffer_s:.2f}s' if max_prebuffer_s else 'off'}"
    )
    print(f"  Tools: {', '.join(registry.names()) if registry else 'disabled'}")
    print("  Speak anytime. Interrupt mid-sentence to test barge-in. Press Ctrl-C to stop.")
    print("============================================================\n", flush=True)

    step_ms: list[float] = []
    frame_idx = 0
    silent_agent_streak = 0
    end_call_frame: int | None = None
    barge_yield_until_f = -1
    suppress_tail_until = 0.0
    barge_asr_buf: list[tuple[float, str]] = []
    last_asr_t: float | None = None
    echo_filter = PlaybackEchoFilter()
    interrupted = False
    t_start = time.perf_counter()

    def record_event(event: dict[str, Any]) -> None:
        if timing_file is not None:
            timing_file.write(json.dumps(event, ensure_ascii=False) + "\n")

    def record_speech_events() -> None:
        for timestamp, event, text in audio.drain_speech_events():
            record_event({"event": event, "t_rel_s": round(timestamp - t_start, 4), "text": text})

    def _record_ui_display(speaker: str, text: str, frame: int) -> None:
        if timing_log_path is None:
            return
        record_event(
            {
                "event": "ui_display",
                "speaker": speaker,
                "frame": frame,
                "t_rel_s": round(time.perf_counter() - t_start, 4),
                "text": text,
            }
        )

    transcript = _LiveTranscript(on_display=_record_ui_display if timing_log_path is not None else None)

    try:
        while True:
            if end_call_frame is not None and frame_idx >= end_call_frame + 12:
                break

            tick_t0 = time.perf_counter()
            now_t = tick_t0
            wav16 = audio.drain_mic_16k()
            raw_asr_delta = asr.feed_audio(wav16) if wav16.size > 0 else ""
            if timing_log_path is not None and raw_asr_delta:
                record_event(
                    {
                        "event": "asr_recognized",
                        "frame": frame_idx,
                        "t_rel_s": round(time.perf_counter() - t_start, 4),
                        "text": raw_asr_delta,
                    }
                )

            speaker_active = audio.is_playing if word_streaming else audio.is_speaking_non_backchannel
            if not speaker_active:
                barge_asr_buf.clear()
            asr_delta = echo_filter.feed(raw_asr_delta, now_t, audio.active_words, last_asr_t is not None and now_t - last_asr_t <= 1.0)

            partner_tokens: list[int] = []
            if asr_delta:
                audio.note_caller_speech(now_t)
                # Accumulate split ASR words at the playback cursor. Explicit stop/wait
                # commands can interrupt on their own once the echo filter releases them.
                if speaker_active:
                    barge_asr_buf.append((now_t, asr_delta))
                    barge_asr_buf = [(ts, txt) for ts, txt in barge_asr_buf if (now_t - ts) <= 1.0]
                    b_words = norm_words("".join(txt for _, txt in barge_asr_buf))
                    enough_speech = (len(b_words) >= 2 or sum(len(w) for w in b_words) >= 8
                                     or not INTERRUPT_WORDS.isdisjoint(b_words))
                    played_dur = audio.current_turn_played_s
                    if enough_speech and (audio.cancel() if word_streaming else audio.interrupt(grace_ms=BARGE_IN_GRACE_MS)):
                        if debug:
                            record_event({"event": "barge_in", "frame": frame_idx, "t_rel_s": now_t - t_start,
                                          "played_s": played_dur, "discarded_s": audio.last_interrupt_cut_s})
                        speech_buf.clear()
                        suppress_tail_until = time.perf_counter() + 0.45
                        transcript.write("Agent", "", frame_idx, flush=True)
                        transcript.end_line()
                        barge_asr_buf.clear()
                        if played_dur >= 0.50:
                            barge_yield_until_f = max(barge_yield_until_f, frame_idx + 4)
                        if played_dur >= 0.75:
                            cut_s = getattr(audio, "last_interrupt_cut_s", 0.0)
                            if isinstance(cut_s, (int, float)) and cut_s >= 0.01:
                                print(f"[Barge-In] audio cut off ({cut_s:.2f}s buffered discarded)", flush=True)
                            else:
                                print("[Barge-In] audio cut off", flush=True)
                transcript.write("You", asr_delta, frame_idx)
                last_asr_t = now_t
                partner_tokens = _tokenize_asr_delta(asr_delta, model.tokenizer)
            transcript.flush_idle_caller(frame_idx)

            due_responses: list[ToolResponse] = []
            while True:
                try:
                    due_responses.append(completed_tools.get_nowait())
                except queue.Empty:
                    break
            for resp in due_responses:
                transcript.end_line()
                print(f"[{frame_idx * FRAME_S:5.1f}s] Tool <- {json.dumps(resp.content)}", flush=True)

            eff_bias = emit_bias - (2.0 if frame_idx <= barge_yield_until_f else 0.0)
            if timing_log_path is not None and partner_tokens:
                record_event(
                    {
                        "event": "model_received",
                        "frame": frame_idx,
                        "t_rel_s": round(time.perf_counter() - t_start, 4),
                        "text": asr_delta,
                        "n_tokens": len(partner_tokens),
                    }
                )
            out = streamer.step(
                partner_tokens,
                tool_responses=due_responses,
                emit_bias=eff_bias,
                **samp_kw,
            )
            step_ms.append((time.perf_counter() - tick_t0) * 1000.0)
            if debug:
                record_speech_events()
                record_event({
                    "event": "tick", "frame": frame_idx, "t_rel_s": round(time.perf_counter() - t_start, 4),
                    "processing_ms": round(step_ms[-1], 2), "agent_delta": out.emitted_text or "",
                    "speaker_buffer_s": round(audio.buffered_seconds, 4),
                    "output_underflows": audio.output_underflows,
                })

            piece = out.emitted_text or ""
            if piece.strip() and time.perf_counter() < suppress_tail_until:
                first = piece.lstrip()[0]
                if first.islower() or not first.isalnum():
                    if debug:
                        record_event({"event": "suppressed_tail", "frame": frame_idx, "text": piece,
                                      "t_rel_s": time.perf_counter() - t_start})
                    piece = ""
                else:
                    suppress_tail_until = 0.0

            if out.tool_calls:
                finish_speech_turn()
                transcript.write("Agent", "", frame_idx, flush=True)
                transcript.end_line()
                for tc in out.tool_calls:
                    print(f"[{frame_idx * FRAME_S:5.1f}s] Tool -> {format_tool_call_brief(tc.name, tc.arguments)}", flush=True)
                    if tc.name == "end_call":
                        end_call_frame = frame_idx
                    elif registry is not None:
                        executor.submit(_run_tool_bg, tc.name, tc.arguments, tc.call_id)
                silent_agent_streak = 0
            elif out.emitted_token is not None:
                if piece:
                    transcript.write("Agent", piece, frame_idx)
                    if isinstance(speech_buf, WordStreamBuffer):
                        audio.update_sentence_deadline(False)
                        for word in speech_buf.push(piece):
                            audio.enqueue_word(word)
                        if speech_buf.ends_sentence():
                            audio.update_sentence_deadline(True)
                    else:
                        speech_buf.push(piece)
                        ready = speech_buf.pop_ready(force=False)
                        if ready:
                            audio.enqueue_speech(ready)
                silent_agent_streak = 0
            else:
                silent_agent_streak += 1
                # During overlap the model may leave longer gaps between words of one response.
                caller_active = last_asr_t is not None and now_t - last_asr_t <= 1.0
                tail_ready = silent_agent_streak >= (14 if caller_active else 7)
                if (
                    (silent_agent_streak == (4 if word_streaming else 2) and speech_buf.ends_sentence())
                    or (silent_agent_streak == 3 and speech_buf.is_backchannel_only())
                    or (tail_ready and speech_buf.has_text())
                ):
                    finish_speech_turn()
                    transcript.write("Agent", "", frame_idx, flush=True)

            frame_idx += 1
            next_target = t_start + frame_idx * FRAME_S
            slack = next_target - time.perf_counter()
            if slack > 0.002:
                time.sleep(min(slack, FRAME_S))
    except KeyboardInterrupt:
        interrupted = True
    finally:
        audio.stop()
        executor.shutdown(wait=False)
        for speaker in list(transcript.pending):
            transcript.write(speaker, "", frame_idx, flush=True)
        transcript.end_line()
        if debug:
            record_speech_events()
        if timing_file is not None:
            timing_file.close()
        if interrupted:
            print("[stop] Interrupted by user.", flush=True)
        if step_ms:
            steady = step_ms[3:] if len(step_ms) > 5 else step_ms
            arr = np.asarray(steady, dtype=np.float64)
            print(
                f"\n[summary] {frame_idx} ticks ({frame_idx * FRAME_S:.1f}s) | "
                f"mean={arr.mean():.1f} ms/tick | p90={np.percentile(arr, 90):.1f} ms/tick | "
                f"output_underflows={audio.output_underflows}",
                flush=True,
            )


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--backend",
        choices=("mlx", "mps"),
        default=_default_backend(),
        help="Inference backend: 'mlx' (4-bit Metal, default on Apple Silicon) or 'mps' (PyTorch MPS BF16)",
    )
    ap.add_argument("--model", default="Trelis/Duplex-text-1", help="HF repo ID or local model directory")
    ap.add_argument("--variant", default=None, help="Model subfolder variant ('mlx-4bit' or 'bf16')")
    ap.add_argument("--quantize-bits", type=int, default=None, choices=(4, 6, 8), help="On-the-fly MLX quantize if loading BF16")
    ap.add_argument("--device", default="auto", help="PyTorch device for --backend mps ('auto', 'mps', 'cuda', 'cpu')")
    ap.add_argument("--dtype", default="bfloat16", help="PyTorch dtype for --backend mps ('bfloat16', 'float16', 'float32')")
    ap.add_argument("--asr", choices=("nemotron", "moonshine"), default="nemotron", help="Streaming ASR backend")
    ap.add_argument("--asr-device", default=_default_asr_device(),
                    help="Device for Nemotron ASR (defaults to MPS when available on Apple Silicon, CPU elsewhere)")
    ap.add_argument("--asr-lookahead", type=int, default=3, choices=(0, 3, 6), help="Nemotron lookahead chunks (0=80ms, 3=320ms, 6=560ms)")
    ap.add_argument(
        "--asr-language",
        default="en-GB",
        help="Nemotron ASR language code ('en-GB', 'en-US', 'auto', etc.; default 'en-GB')",
    )
    ap.add_argument(
        "--tts",
        choices=("kyutai", "qwen", "phonon", "pocket", "kokoro", "none"),
        default=default_tts_backend(),
        help="Speech synthesis backend (Kyutai MLX on Apple Silicon, Phonon CPU elsewhere)",
    )
    ap.add_argument("--tts-speed", type=float, default=1.15, help="Speech tempo, 0.5 to 2.0 (default 1.15)")
    ap.add_argument("--kyutai-codebooks", type=int, choices=(16, 24), default=24,
                    help="Kyutai audio codebooks (16 for more GPU headroom, default 24)")
    ap.add_argument("--debug", action="store_true", help="Save a local session log, timing trace and stereo call WAV in debug_sessions/")
    ap.add_argument("--no-kyutai-quantize", action="store_true", help="Keep Kyutai TTS weights at native precision")
    ap.add_argument(
        "--voice",
        default=None,
        help="Voice preset, e.g. vctk/p333_023.wav (Kyutai), Aiden (Qwen), Hadley (Phonon), alba (PocketTTS), af_heart (Kokoro)",
    )
    ap.add_argument(
        "--max-prebuffer-s",
        type=float,
        default=0.40,
        help="Cap queued speaker audio ahead of playback in seconds (0 disables backpressure; default 0.40)",
    )
    ap.add_argument(
        "--timing-log",
        type=Path,
        default=None,
        help="Optional JSONL path logging separate ASR recognition, model ingestion, and UI display timestamps",
    )
    ap.add_argument("--soul", type=Path, default=Path("SOUL.md"), help="Path to system prompt file")
    ap.add_argument("--no-tools", action="store_true", help="Disable tool calling for pure conversational mode")
    ap.add_argument("--no-aec", action="store_true", help="Disable WebRTC AEC3 echo cancellation")
    ap.add_argument(
        "--agc",
        action="store_true",
        help="Enable WebRTC automatic gain control (useful with headphones or quiet mics; off by default to avoid amplifying speaker echo)",
    )
    ap.add_argument("--record", type=Path, default=None, help="Optional stereo WAV recording path (L=mic, R=speaker)")
    ap.add_argument("--temperature", type=float, default=0.7, help="Spoken token sampling temperature")
    ap.add_argument("--emit-bias", type=float, default=0.0, help="Additive EmitHead logit bias")
    ap.add_argument("--text-test", type=str, default=None, help="Run offline 80 ms text benchmark without mic/speaker")
    return ap


class _Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, text):
        self.log.write(text)
        return self.console.write(text)

    def flush(self):
        self.log.flush()
        self.console.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.asr == "moonshine":
        args.asr_device = "cpu"
    if not 0.5 <= args.tts_speed <= 2.0:
        parser.error("--tts-speed must be between 0.5 and 2.0")
    if args.max_prebuffer_s < 0.0:
        parser.error("--max-prebuffer-s must be >= 0")
    if not args.debug:
        _run(args)
        return

    root = Path("debug_sessions").resolve()
    root.mkdir(exist_ok=True)
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    folder = Path(tempfile.mkdtemp(prefix=stamp + "-", dir=root))
    if not args.text_test:
        args.record = args.record or folder / "call.wav"
        args.timing_log = args.timing_log or folder / "timing.jsonl"
    with (folder / "session.log").open("w", buffering=1, encoding="utf-8") as log:
        with contextlib.redirect_stdout(_Tee(sys.stdout, log)), contextlib.redirect_stderr(_Tee(sys.stderr, log)):
            print(f"[debug] Session directory: {folder}", flush=True)
            print("[debug] Settings:", json.dumps(vars(args), default=str), flush=True)
            try:
                _run(args)
            except Exception:
                traceback.print_exc(file=log)
                raise
            finally:
                print(f"\n[debug] Session directory: {folder}", flush=True)


def _run(args: argparse.Namespace) -> None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    system_prompt = _load_soul_prompt(args.soul)
    registry = None if args.no_tools else build_default_tools()

    print(f"[init] Loading Duplex-Text-1 ({args.backend}) from {args.model}...", flush=True)
    model, backend_label = _load_duplex_backend(
        args.backend,
        args.model,
        variant=args.variant,
        device=args.device,
        dtype_name=args.dtype,
        quantize_bits=args.quantize_bits,
        token=token,
    )

    if args.text_test:
        run_text_test(
            model,
            backend_label=backend_label,
            system_prompt=system_prompt,
            prompt_text=args.text_test,
            registry=registry,
            temperature=args.temperature,
            emit_bias=args.emit_bias,
        )
        return

    run_live_voice_loop(
        model,
        backend_label=backend_label,
        system_prompt=system_prompt,
        registry=registry,
        asr_backend=args.asr,
        asr_device=args.asr_device,
        asr_lookahead=args.asr_lookahead,
        asr_language=args.asr_language,
        tts_backend=args.tts,
        tts_speed=args.tts_speed,
        kyutai_quantize=not args.no_kyutai_quantize,
        kyutai_codebooks=args.kyutai_codebooks,
        voice=args.voice,
        use_aec=not args.no_aec,
        auto_gain_control=args.agc,
        record_path=args.record,
        temperature=args.temperature,
        emit_bias=args.emit_bias,
        token=token,
        max_prebuffer_s=args.max_prebuffer_s if args.max_prebuffer_s > 0.0 else None,
        timing_log_path=args.timing_log,
        debug=args.debug,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
