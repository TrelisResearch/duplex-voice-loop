"""Automated unit and cross-backend parity tests for duplex-voice-loop.

Verifies:
1. Exact FP32 streaming parity between PyTorch (`DuplexText1`) and native MLX (`MLXDuplexText1`)
   across prefill, ragged partner/tool/deferred-self ticks, 4-channel frame-clock MRoPE, and
   Gated DeltaNet recurrent states.
2. End-to-end 4-bit MLX conversion (`convert_to_mlx_quantized`) + reload + live streaming ticks.
3. Multi-call atomic `<tool_call>` bursts, non-destructive newline peek rollback, and stale-call
   cancellation on `MLXDuplexStreamer`.
4. Instant short-backchannel flushing in `SpeechClauseBuffer` and local `ToolRegistry` execution.
5. Zero proprietary serving-engine disclosures anywhere in the repository.
"""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as mx_nn
import numpy as np
import pytest
import torch
from safetensors.torch import save_file as torch_save_file
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from audio_io import SpeechClauseBuffer, is_short_backchannel
from convert_mlx_4bit import convert_to_mlx_quantized
from duplex_inference import DuplexText1, ToolResponse
from duplex_mlx import MLXDuplexText1
from duplex_mps import pick_torch_device
from tools import build_default_tools


class _TinyTokenizer:
    """Deterministic minimal tokenizer matching the Qwen3.5 tool-tag contract for fast unit tests."""

    def __init__(self) -> None:
        self._tok2id: dict[str, int] = {
            "<|endoftext|>": 0,
            "<|im_start|>": 1,
            "<|im_end|>": 2,
            "<tool_call>": 3,
            "</tool_call>": 4,
            "<tool_response>": 5,
            "</tool_response>": 6,
            "\n": 7,
            "system": 8,
            "user": 9,
            "assistant": 10,
            "<function=": 11,
            "get_weather": 12,
            ">": 13,
            "<parameter=city>": 14,
            "Dublin": 15,
            "London": 16,
            "</parameter>": 17,
            "</function>": 18,
            "hello": 19,
            "world": 20,
            "sure": 21,
            "okay": 22,
            " ": 23,
        }
        self._id2tok: dict[int, str] = {v: k for k, v in self._tok2id.items()}
        self.vocab_size = 256
        self.all_special_ids = [0, 1, 2]
        self.eos_token_id = 2

    def convert_tokens_to_ids(self, tok: str) -> int | None:
        return self._tok2id.get(tok)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text in self._tok2id:
            return [self._tok2id[text]]
        out: list[int] = []
        i = 0
        # Longest-prefix greedy match against known special tokens, else deterministic byte hash into [24, 250].
        keys = sorted(self._tok2id.keys(), key=len, reverse=True)
        while i < len(text):
            matched = False
            for k in keys:
                if text.startswith(k, i):
                    out.append(self._tok2id[k])
                    i += len(k)
                    matched = True
                    break
            if not matched:
                out.append(24 + (ord(text[i]) % 220))
                i += 1
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        pieces: list[str] = []
        for idx in ids:
            if skip_special_tokens and idx in self.all_special_ids:
                continue
            pieces.append(self._id2tok.get(int(idx), f"t{idx}"))
        return "".join(pieces)


def _export_tiny_duplex_checkpoint(root: Path, *, seed: int = 7) -> _TinyTokenizer:
    """Create a real tiny 4-layer Qwen3.5 (3 DeltaNet + 1 full-attn) Duplex-Text-1 checkpoint."""
    torch.manual_seed(seed)
    cfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        full_attention_interval=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        tie_word_embeddings=True,
        rms_norm_eps=1e-6,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.5,
            "mrope_interleaved": True,
            "mrope_section": [4, 2, 2],
        },
    )
    lm = Qwen3_5ForCausalLM(cfg).float().eval()
    root.mkdir(parents=True, exist_ok=True)
    lm.save_pretrained(str(root), safe_serialization=True)

    # Save deterministic FP32 duplex heads.
    h = cfg.hidden_size
    b = 32
    heads = {
        "partner_emb": torch.randn(h, dtype=torch.float32) * 0.05,
        "self_emb": torch.randn(h, dtype=torch.float32) * 0.05,
        "tool_emb": torch.randn(h, dtype=torch.float32) * 0.05,
        "tick_emb": torch.randn(h, dtype=torch.float32) * 0.05,
        "emit_head.net.0.weight": torch.randn(b, h, dtype=torch.float32) * 0.08,
        "emit_head.net.0.bias": torch.randn(b, dtype=torch.float32) * 0.02,
        "emit_head.net.2.weight": torch.randn(1, b, dtype=torch.float32) * 0.08,
        "emit_head.net.2.bias": torch.tensor([0.15], dtype=torch.float32),
    }
    torch_save_file(heads, str(root / "duplex_heads.safetensors"))
    (root / "duplex_config.json").write_text(
        json.dumps({"emit_bottleneck": b, "supports_tools": True}, indent=2),
        encoding="utf-8",
    )
    return _TinyTokenizer()


def test_pytorch_vs_mlx_exact_streaming_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prove PyTorch DuplexText1 and native MLX MLXDuplexText1 match to <1e-4 across 14 streaming ticks."""
    tok = _export_tiny_duplex_checkpoint(tmp_path)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: tok)

    pt_model = DuplexText1.from_pretrained(str(tmp_path), variant="bf16", dtype=torch.float32, device="cpu", use_kernels=False)
    mlx_model = MLXDuplexText1.from_pretrained(str(tmp_path), variant="bf16")

    sys_prompt = "You are a concise voice assistant."
    pt_st = pt_model.new_streamer(sys_prompt, device="cpu")
    mlx_st = mlx_model.new_streamer(sys_prompt)

    schedule: list[tuple[list[int], list[int], bool]] = [
        ([19, 20], [], False),
        ([], [], True),
        ([21], [], True),
        ([], [], False),
        ([22, 19, 20], [], True),
        ([], [], True),
        ([], [5, 15, 6], False),
        ([], [], True),
        ([21], [], False),
        ([], [], True),
        ([19], [5, 16, 6], True),
        ([], [], True),
        ([], [], False),
        ([22], [], True),
    ]

    max_emit_diff = 0.0
    for f, (p_toks, t_toks, do_emit) in enumerate(schedule):
        pt_out = pt_st.step(p_toks, tool_tokens=t_toks, force_emit=do_emit, temperature=0.0)
        mlx_out = mlx_st.step(p_toks, tool_tokens=t_toks, force_emit=do_emit, temperature=0.0)
        diff = abs(pt_out.emit_logit - mlx_out.emit_logit)
        max_emit_diff = max(max_emit_diff, diff)
        assert diff < 1e-4, f"Frame {f}: emit_logit mismatch pt={pt_out.emit_logit} mlx={mlx_out.emit_logit}"
        assert pt_out.emitted_token == mlx_out.emitted_token, (
            f"Frame {f}: greedy token mismatch pt={pt_out.emitted_token} mlx={mlx_out.emitted_token}"
        )

    assert max_emit_diff < 1e-4


def test_pause_speech_pytorch_mlx_parity_and_tool_exemption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify pause_speech suppresses spoken tokens identically across PyTorch & MLX while keeping tools active."""
    tok = _export_tiny_duplex_checkpoint(tmp_path, seed=29)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: tok)

    pt_model = DuplexText1.from_pretrained(str(tmp_path), dtype=torch.float32, device="cpu", use_kernels=False)
    mlx_model = MLXDuplexText1.from_pretrained(str(tmp_path), variant="bf16")

    pt_st = pt_model.new_streamer("You are a concise voice agent.")
    mlx_st = mlx_model.new_streamer("You are a concise voice agent.")

    # (partner_tokens, force_emit, pause_speech)
    schedule = [
        ([19], True, False),
        ([20], True, True),
        ([21], False, True),
        ([], True, True),
        ([], True, False),
    ]
    for f, (p_toks, do_emit, pause) in enumerate(schedule):
        pt_out = pt_st.step(p_toks, force_emit=do_emit, pause_speech=pause, temperature=0.0)
        mlx_out = mlx_st.step(p_toks, force_emit=do_emit, pause_speech=pause, temperature=0.0)
        assert abs(pt_out.emit_logit - mlx_out.emit_logit) < 1e-4, f"Frame {f} emit_logit mismatch"
        assert pt_out.emitted_token == mlx_out.emitted_token
        assert pt_out.speech_paused == mlx_out.speech_paused
        if pause and do_emit:
            assert pt_out.emitted_token is None and pt_out.speech_paused is True
        elif pause and not do_emit:
            assert pt_out.emitted_token is None and pt_out.speech_paused is False
        elif do_emit:
            assert pt_out.emitted_token is not None and pt_out.speech_paused is False

    # Verify MLX tool bursts execute even while pause_speech=True.
    scripted = [3, 11, 12, 13, 14, 15, 17, 18, 4, 19]
    cursor = {"i": 0}

    def _fake_lm_head(_hidden: mx.array) -> mx.array:
        idx = cursor["i"]
        tid = scripted[min(idx, len(scripted) - 1)]
        cursor["i"] = idx + 1
        logits = np.full((1, tok.vocab_size), -100.0, dtype=np.float32)
        logits[0, tid] = 10.0
        return mx.array(logits)

    monkeypatch.setattr(mlx_model, "lm_head_logits", _fake_lm_head)
    tools = [
        {
            "name": "get_weather",
            "description": "Weather lookup",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
    ]
    st_tool = mlx_model.new_streamer("Use tools.", tools=tools)
    out = st_tool.step([19], force_emit=True, pause_speech=True, temperature=0.0)
    assert out.speech_paused is False
    assert len(out.tool_calls) == 1 and out.tool_calls[0].name == "get_weather"


def test_mlx_4bit_quantize_save_and_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Convert tiny BF16 checkpoint -> 4-bit MLX, reload, and verify clean streaming ticks."""
    src_dir = tmp_path / "src_fp"
    out_dir = tmp_path / "out_mlx4"
    tok = _export_tiny_duplex_checkpoint(src_dir, seed=11)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: tok)

    summary = convert_to_mlx_quantized(
        str(src_dir),
        out_dir,
        bits=4,
        group_size=32,
        quantize_embeddings=True,
        include_tokenizer=False,
    )
    assert (out_dir / "model.safetensors").exists()
    assert (out_dir / "duplex_heads.safetensors").exists()
    assert summary["bits"] == 4

    q_model = MLXDuplexText1.from_pretrained(str(out_dir))
    # Verify DeltaNet scalar gates stayed unquantized while full-attn projections quantized.
    for layer in q_model.backbone.model.layers:
        if layer.is_linear:
            assert isinstance(layer.linear_attn.in_proj_a, mx_nn.Linear)
            assert isinstance(layer.linear_attn.in_proj_b, mx_nn.Linear)
        else:
            assert isinstance(layer.self_attn.q_proj, mx_nn.QuantizedLinear)

    st = q_model.new_streamer("You are a helpful assistant.")
    for f in range(6):
        out = st.step([19] if f == 0 else [], force_emit=(f % 2 == 1), temperature=0.0)
        assert np.isfinite(out.emit_logit)
        assert 0.0 <= out.emit_prob <= 1.0


def test_mlx_multicall_atomic_burst_rollback_and_cancellation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify multi-call atomic burst, non-destructive newline peek rollback, and stale-call dropping."""
    tok = _export_tiny_duplex_checkpoint(tmp_path, seed=19)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: tok)
    mlx_model = MLXDuplexText1.from_pretrained(str(tmp_path), variant="bf16")

    # Scripted token sequence emitted by lm_head_logits:
    # Call 1 (<tool_call>...Dublin...</tool_call>), newline, Call 2 (<tool_call>...London...</tool_call>),
    # then a spurious newline followed by normal spoken token "hello" (which MUST trigger rollback!).
    scripted = [
        3, 11, 12, 13, 14, 15, 17, 18, 4,  # call 1
        7,                                  # newline -> peek finds <tool_call>
        3, 11, 12, 13, 14, 16, 17, 18, 4,  # call 2
        7,                                  # newline -> peek finds 'hello' (NOT <tool_call>) -> ROLLBACK!
        19,
    ]
    cursor = {"i": 0}

    def _fake_lm_head(_hidden: mx.array) -> mx.array:
        idx = cursor["i"]
        tid = scripted[min(idx, len(scripted) - 1)]
        cursor["i"] += 1
        logits = np.full((1, 256), -10.0, dtype=np.float32)
        logits[0, tid] = 20.0
        return mx.array(logits)

    monkeypatch.setattr(mlx_model, "lm_head_logits", _fake_lm_head)
    tools = build_default_tools().schemas()
    st = mlx_model.new_streamer("You are a concise concierge.", tools=tools)

    out = st.step([19], force_emit=True, temperature=0.0)
    assert len(out.tool_calls) == 2
    assert out.tool_calls[0].name == "get_weather"
    assert out.tool_calls[0].arguments == {"city": "Dublin"}
    assert out.tool_calls[1].arguments == {"city": "London"}
    assert len(st.pending_call_ids) == 2

    # Confirm the trailing newline was rolled back cleanly so KV cache offset == seq_pos!
    assert st.cache is not None
    full_offsets = [c.offset for c in st.cache if hasattr(c, "offset")]
    assert all(off == st.seq_pos for off in full_offsets)

    # Cancel call 0 and verify its delayed ToolResponse is dropped cleanly while call 1 is accepted.
    c0, c1 = out.tool_calls[0].call_id, out.tool_calls[1].call_id
    assert c0 is not None and c1 is not None
    st.cancel_pending_calls([c0])
    out2 = st.step(
        [],
        tool_responses=[
            ToolResponse(content={"city": "Dublin", "temp_c": 13}, call_id=c0),
            ToolResponse(content={"city": "London", "temp_c": 15}, call_id=c1),
        ],
        force_emit=False,
        temperature=0.0,
    )
    assert out2.dropped_tool_responses == 1
    assert c1 not in st.pending_call_ids


def test_speech_clause_buffer_instant_backchannels_and_tools(tmp_path: Path) -> None:
    """Short vocal backchannels flush immediately; normal speech batches by clause/sentence."""
    assert is_short_backchannel("Mm-hmm.")
    assert is_short_backchannel("Uh-huh,")
    assert is_short_backchannel("Got it.")
    assert not is_short_backchannel("Let me check your order right now.")

    buf = SpeechClauseBuffer()
    buf.push("Mm-hmm.")
    assert buf.pop_ready(force=False) == "Mm-hmm."

    buf.push("Yeah, ")
    assert buf.pop_ready(force=False) == "Yeah,"

    buf.push("Sure, let me check order NW4821 for you. ")
    assert buf.pop_ready(force=False) == "Sure, let me check order NW4821 for you."

    buf.push("It is $68.")
    assert buf.pop_ready(force=False) is None
    buf.push("00 with Dr.")
    assert not buf.ends_sentence()
    buf.push(" Patel today.")
    assert buf.ends_sentence()
    assert buf.pop_ready(force=True) == "It is $68.00 with Dr. Patel today."

    import collections

    from audio_io import is_likely_self_echo, norm_words

    active = collections.deque(norm_words("Your order 821 is for a Linen Throw Blanket eligible for refund."))
    assert is_likely_self_echo("your order is for a linen throw blanket", active)
    assert not is_likely_self_echo("refund", active, caller_recently_spoke=True)
    assert not is_likely_self_echo("actually yes go ahead and refund it", active)

    reg = build_default_tools(notes_dir=tmp_path / "notes")
    assert reg.execute("lookup_order", {"order_id": "NW4821"})["item"] == "Ceramic Table Lamp"
    saved = reg.execute("save_note", {"title": "Test Note", "body": "Hello from Mac"})
    assert saved["saved"] is True
    assert Path(saved["path"]).exists()
    assert pick_torch_device("cpu") == "cpu"


def test_no_proprietary_serving_disclosures() -> None:
    """Guardrail: never leak internal batched/compacted Dialt serving code into this public harness."""
    forbidden = (
        "BatchedDuplexStreamer",
        "CompactableDuplexStreamer",
        "SessionTickInput",
        "_run_text_model_ragged_masked",
        "_select_kept_kv_positions",
        "serving_engine",
    )
    repo_root = Path(__file__).resolve().parent.parent
    for path in repo_root.rglob("*"):
        if not path.is_file() or ".git" in path.parts or ".venv" in path.parts:
            continue
        if path.name == "test_duplex_backends.py":
            continue
        if path.suffix in {".py", ".md", ".toml"}:
            txt = path.read_text(encoding="utf-8", errors="ignore")
            hits = [term for term in forbidden if term in txt]
            assert not hits, f"Forbidden serving symbols {hits} found in {path}"
