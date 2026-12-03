# duplex-voice-loop

Full-duplex 80 ms on-device voice agent loop for Apple Silicon Macs (M1 to M4), running [`Trelis/Duplex-text-1`](https://huggingface.co/Trelis/Duplex-text-1) with both **4-bit MLX** and **PyTorch MPS (BF16)** backends.

## What is included

- **Two local Apple Silicon backends:**
  - `--backend mlx` (default on Apple Silicon): native MLX Qwen3.5 backbone (24 Gated DeltaNet layers + 8 full-attention layers with exact 4-channel MRoPE frame-clock attention), FP32 `EmitHead` and stream embeddings, 4-bit quantized weights (`~2.4 GB`), atomic multi-call `<tool_call>` bursts with rollback, and stale-call cancellation.
  - `--backend mps`: PyTorch MPS BF16 backend (`~8.5 GB` unified memory) using `DuplexText1.from_pretrained` with automatic Metal shader warmup and CPU fallback enabled.
- The microphone stays open during playback. WebRTC AEC3 (`livekit.rtc.AudioProcessingModule`) consumes the native 24 kHz speaker output directly as its echo reference for the 16 kHz microphone stream.
- Kyutai TTS 1.6B streams 24 kHz mono speech on Apple Silicon. Each completed word enters the same running synthesis turn. Confirmed barge-in discards buffered audio immediately and resets the generation and codec state. Gradium Phonon-31m-en provides the lightweight CPU fallback.
- The model decides when to say a backchannel. During Kyutai or Qwen playback, recognized caller speech can interrupt even after the model pauses. “Stop” and “wait” count as single-word interruptions after echo filtering. Clause-based engines let short acknowledgments such as “Mm-hmm” finish during overlap.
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

Run live voice on Apple Silicon with 4-bit MLX, Kyutai TTS, and balanced Nemotron ASR (`lookahead=3`, `lang=en-GB`) on MPS. The first run downloads the Duplex `mlx-4bit/` weights (about 2.4 GB), the Kyutai checkpoint and Mimi codec (about 4.1 GB together), and the selected voice embedding.

```bash
uv run duplex_voice_loop.py --backend mlx --asr-device mps
```

Run with **PyTorch MPS (BF16)** (~8.5 GB unified memory):

```bash
uv run duplex_voice_loop.py --backend mps
```

Quick offline benchmark (no microphone or speaker needed) to verify `ms/tick` and live tool calling:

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

Run a call and press Ctrl-C to finish. The CLI prints the session directory at startup and shutdown.

```bash
uv run duplex_voice_loop.py --backend mlx --asr-device mps --debug
```

Each run gets its own local `debug_sessions/<UTC timestamp>-<suffix>/` directory. `session.log` captures the settings, Python console output, conversation, tool calls and errors. `timing.jsonl` records recognition, model input, emitted text, TTS submissions, speaker playback markers, interruptions, and per-tick processing time. `call.wav` is written when the call ends, with the processed microphone on the left and speaker output on the right at 16 kHz. Explicit `--record` and `--timing-log` paths override the defaults. The session directories are git-ignored.

## Useful flags

Wait for `Speak anytime` before talking. The CLI warms the Duplex model, runs the recognizer on disposable audio, and synthesizes a short phrase silently on the playback worker. It opens the audio devices and prints the ready message once startup succeeds.

To measure first-word latency, real-time factor and barge-in reset on the Mac speaker, run `uv run --extra dev pytest -vs tests/kyutai_device_smoke.py`. For a synthesis-to-recognition check without playback, run `uv run --extra dev pytest -v tests/real_voice_smoke.py`.

- `--tts kyutai` is the Apple Silicon default. It uses 24 codebooks and 8-bit MLX weights. `--kyutai-codebooks 16` reduces GPU work. `--no-kyutai-quantize` selects native precision. The default voice is `vctk/p333_023.wav`. The available voices and their attributions are listed in the [third-party notices](THIRD_PARTY_NOTICES.md).
- Try Qwen on Apple Silicon with `uv run --extra qwen duplex_voice_loop.py --backend mlx --asr-device mps --tts qwen --debug`. The first run builds a Metal decoder from pinned sources using the Xcode Command Line Tools. Qwen3-TTS 0.6B CustomVoice accepts new words during the same utterance and streams 24 kHz audio. The English presets are `Aiden` (default) and `Ryan`.
- Both voices use the same normalized word stream. The transcript and tool calls keep the original spelling. For example, `$68.50` becomes “sixty eight dollars fifty cents” and `NW4821` becomes “N W four eight two one.” Qwen parks its decoder when it needs another text token. When words arrive slowly it buffers more audio before playback to reduce audible gaps.
- To hear a matched A/B, run `uv run --extra dev --extra qwen pytest -q -s tests/tts_comparison.py`. It plays and saves both voices in `tmp/tts-comparison/` at 24 kHz and 1.15× tempo, using the same speaker callback and startup buffer. One phrase receives a word every 80 ms. The second reproduces the uneven arrivals from the recorded $68 lamp reply. The test measures first word to audible callback, generation time divided by utterance duration (including input waits), and interruption to worker reset.
- `--tts phonon` is the default on other platforms. It streams Apache-2.0 **Gradium Phonon-31m-en** (`ptts`, `q8_0`, 24 kHz Rust CPU runtime, `Hadley` default voice).
- `--asr-lookahead 3` (`320 ms`, balanced default), `--asr-lookahead 6` (`560 ms`, highest accuracy), or `--asr-lookahead 0` (`80 ms`, lowest latency, lower accuracy).
- `--asr-language en-GB` (default) keeps English speech locked to English without non-English auto-detect hallucinations; pass `--asr-language en-US` or `--asr-language auto` to override.
- `--agc` enables WebRTC automatic gain control (improves quiet mics when wearing headphones; off by default because it reduces loudspeaker AEC3 ERLE by ~15 dB and amplifies residual speaker echo).
- `--max-prebuffer-s 0.40` bounds how much synthesized audio queues ahead of the speaker callback (default `0.40`, set `0` to disable backpressure). Clause-based CPU engines allow up to 150 ms of the audible clause to finish on barge-in.
- `--timing-log trace.jsonl` writes separate timestamps for ASR recognition (`asr_recognized`), model ingestion (`model_received`), and terminal print (`ui_display`) to diagnose overlap and display lag cleanly.
- `--tts-speed 1.25` for faster speech. The default is 1.15. Use 1.0 for the original pace. Kyutai adds zero forced frames between words. Kyutai, Qwen, Phonon and PocketTTS apply pitch-preserving tempo adjustment as audio arrives.
- For a low-latency speaker test on Mac, run `uv run duplex_voice_loop.py --backend mlx --asr-device mps --record mac_test.wav`. Press Ctrl-C to finish and write the recording.
- `--asr nemotron` uses MPS by default on Apple Silicon when available. `--asr-device cpu` selects CPU explicitly. `--asr moonshine` uses the lightweight CPU recognizer.
- `--tts pocket`, `--tts kokoro` and `--tts none` are also available.
- `--voice Hadley` (Phonon presets: `Hadley`, `Harper`, `Juniper`, `Everly`, `Easton`, `Preston`, `Trevor`, `Miles`; PocketTTS presets: `alba`, `marius`, `cosette`, `jean`, `fantine`, `javert`, `eponine`, `azelma`; Kokoro presets: `af_heart`, `af_bella`, `am_michael`)
- `--soul SOUL.md` to customize the assistant persona and instructions
- `--no-tools` for pure conversational turn-taking and backchanneling
- `--no-aec` to disable WebRTC AEC3 (for example when using headphones)
- `--record call.wav` to save a synchronized 16 kHz stereo WAV recording (left channel = mic, right channel = speaker)

## Things to ask on a test call

| Say | What to look for |
|---|---|
| “Check order N W four eight two one. My lamp arrived cracked.” | `lookup_order` returns the $68 ceramic table lamp. Interrupt with “How much was it?” during the answer. |
| “Check order three three one zero five.” | The second sample order, `33105`, is a $54 linen throw blanket. Other IDs return a lookup error. |
| “Can you refund it?” | The assistant can explain eligibility and direct you to the retailer. Orders in this demo are read-only. |
| “What time is it here?” | `get_current_time` reads the date, time, and time zone on your Mac. |
| “What's the weather in Dublin?” | `get_weather` returns the offline sample of 13 °C and partly cloudy. |
| “Save a note titled Shopping list that says buy milk.” | `save_note` writes a text file in `notes/` and prints its path in the tool result. |
| “That's everything. Goodbye.” | `end_call` closes the call. |

The `You` line shows the accepted ASR text sent to the model. The console briefly holds the last word so fragments such as “re” and “fund” can print together. The model receives each fragment as soon as the echo filter releases it.

## Adding a tool

Edit `tools.py` and decorate any Python function with `@reg.register(...)`. All registered tools run asynchronously on a worker thread pool and feed `<tool_response>` frames back into `Duplex-Text-1` as soon as they finish.

## Development and tests

Run the automated test suite (includes exact FP32 PyTorch-vs-MLX streaming parity across Gated DeltaNet and 4-channel frame-clock MRoPE, 4-bit MLX quantization round-trip, multi-call atomic burst rollback, and stale-call cancellation):

```bash
uv run --extra dev pytest -v
uv run --extra dev ruff check .
```

## License

Licensed under the **PolyForm Small Business License 1.0.0** (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)).
