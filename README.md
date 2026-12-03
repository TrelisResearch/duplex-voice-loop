# duplex-voice-loop

Full-duplex 80 ms on-device voice-to-text and tool-calling loop for Apple Silicon Macs (M1 to M4), running [`Trelis/Duplex-text-1`](https://huggingface.co/Trelis/Duplex-text-1) with both **4-bit MLX** and **PyTorch MPS (BF16)** backends.

## What is included

- **Two local Apple Silicon backends:**
  - `--backend mlx` (default on Apple Silicon): native MLX Qwen3.5 backbone (24 Gated DeltaNet layers + 8 full-attention layers with exact 4-channel MRoPE frame-clock attention), FP32 `EmitHead` and stream embeddings, 4-bit quantized weights (`~2.4 GB`), atomic multi-call `<tool_call>` bursts with rollback, and stale-call cancellation.
  - `--backend mps`: PyTorch MPS BF16 backend (`~8.5 GB` unified memory) using `DuplexText1.from_pretrained` with automatic Metal shader warmup and CPU fallback enabled.
- **Live microphone to duplex text + tools:** Continuous 16 kHz microphone capture feeds streaming ASR into the 80 ms `Duplex-Text-1` clock and streams overlapping caller speech, agent replies, mid-sentence barge-in yields, and async tool execution straight to the terminal with zero TTS latency or speaker echo.
- **Streaming ASR (`streaming_asr.py`):** supports `nvidia/nemotron-3.5-asr-streaming-0.6b` (`320 ms` balanced or `80 ms` lowest-latency chunk mode) and lightweight CPU `moonshine-voice` (`--asr moonshine`).
- **Hackable local tools (`tools.py`) and editable persona (`SOUL.md`):** tools execute asynchronously in a background thread pool so the 80 ms frame clock never blocks while a tool runs.

## Requirements (macOS Apple Silicon)

1. Install PortAudio and `uv`:

```bash
brew install portaudio uv
```

2. Authenticate with Hugging Face (required while `Trelis/Duplex-text-1` is gated or private):

```bash
export HF_TOKEN=hf_...
```

## Quickstart

Run live microphone -> streaming Nemotron ASR -> 4-bit MLX `Duplex-Text-1` -> live terminal text and tools. The first run downloads the Duplex `mlx-4bit/` weights (about 2.4 GB) and Nemotron streaming ASR.

```bash
uv run duplex_voice_loop.py --backend mlx --asr-device mps
```

Run with **PyTorch MPS (BF16)** (~8.5 GB unified memory):

```bash
uv run duplex_voice_loop.py --backend mps
```

Quick offline benchmark (no microphone needed) to verify `ms/tick` and live tool calling:

```bash
uv run duplex_voice_loop.py --backend mlx --text-test "Can you check order NW4821?"
uv run duplex_voice_loop.py --backend mps --text-test "Can you check order NW4821?"
```

## Converting BF16 weights to 4-bit MLX locally

If you have a local BF16 checkout or want custom bit-width (`4`, `6`, or `8`) or group size (`32`, `64`, or `128`), convert directly with `convert_mlx_4bit.py`:

```bash
uv run convert_mlx_4bit.py --src Trelis/Duplex-text-1 --out ./models/duplex-text-1-mlx-4bit --bits 4 --group-size 64
uv run duplex_voice_loop.py --backend mlx --model ./models/duplex-text-1-mlx-4bit
```

Small Gated DeltaNet scalar gate projections (`in_proj_a`, `in_proj_b`) and the FP32 `duplex_heads.safetensors` (`EmitHead` and stream embeddings) stay full precision for calibration parity.

## Recording a debug session

Run a session and press Ctrl-C to finish. The CLI prints the session directory at startup and shutdown.

```bash
uv run duplex_voice_loop.py --backend mlx --asr-device mps --debug
```

Each run gets its own local `debug_sessions/<UTC timestamp>-<suffix>/` directory containing `session.log`, `timing.jsonl` (ASR recognition, model ingestion, UI display, and per-tick processing time), and `mic.wav` (16 kHz mono microphone recording). Explicit `--record` and `--timing-log` paths override the defaults. The session directories are git-ignored.

## Useful flags

Wait for `Speak anytime` before talking. The CLI warms the Duplex model and runs the recognizer on disposable audio before opening the microphone.

- `--asr-lookahead 3` (`320 ms`, balanced default), `--asr-lookahead 6` (`560 ms`, highest accuracy), or `--asr-lookahead 0` (`80 ms`, lowest latency, lower accuracy).
- `--asr-language en-GB` (default) keeps English speech locked to English without non-English auto-detect hallucinations; pass `--asr-language en-US` or `--asr-language auto` to override.
- `--asr nemotron` uses MPS by default on Apple Silicon when available. `--asr-device cpu` selects CPU explicitly. `--asr moonshine` uses the lightweight CPU recognizer.
- `--timing-log trace.jsonl` writes separate timestamps for ASR recognition (`asr_recognized`), model ingestion (`model_received`), and terminal print (`ui_display`).
- `--soul SOUL.md` to customize the assistant persona and instructions.
- `--no-tools` for pure conversational turn-taking and backchanneling.
- `--record mic.wav` to save a 16 kHz mono WAV recording of the microphone input.

## Things to ask on a test session

| Say | What to look for |
|---|---|
| “Check order N W four eight two one. My lamp arrived cracked.” | `lookup_order` returns the $68 ceramic table lamp. Interrupt with “How much was it?” while the reply streams to see Duplex yield and answer your interruption. |
| “Check order three three one zero five.” | The second sample order, `33105`, is a $54 linen throw blanket. Other IDs return a lookup error. |
| “Can you refund it?” | The assistant explains eligibility and directs you to the retailer. Orders in this demo are read-only. |
| “What time is it here?” | `get_current_time` reads the date, time, and time zone on your Mac. |
| “What's the weather in Dublin?” | `get_weather` returns the offline sample of 13 °C and partly cloudy. |
| “Save a note titled Shopping list that says buy milk.” | `save_note` writes a text file in `notes/` and prints its path in the tool result. |
| “That's everything. Goodbye.” | `end_call` closes the session. |

## Adding a tool

Edit `tools.py` and decorate any Python function with `@reg.register(...)`. All registered tools run asynchronously on a worker thread pool and feed `<tool_response>` frames back into `Duplex-Text-1` as soon as they finish.

## Development and tests

Run the automated test suite (includes exact FP32 PyTorch-vs-MLX streaming parity across Gated DeltaNet and 4-channel frame-clock MRoPE, 4-bit MLX quantization round-trip, `pause_speech` parity, multi-call atomic burst rollback, stale-call cancellation, and Nemotron STFT framing checks):

```bash
uv run --extra dev pytest -v
uv run --extra dev ruff check .
```

## License

Licensed under the **PolyForm Small Business License 1.0.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
