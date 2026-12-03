"""Native Apple Silicon MLX backend for Duplex-Text-1 (4-bit / 8-bit / BF16).

Implements exact 4-channel MRoPE frame-clock attention over mlx-lm's native Qwen3.5
backbone (24 Gated DeltaNet recurrent layers + 8 full-attention layers), FP32 duplex
stream embeddings and binary EmitHead, 1-forward deferred-self stepping, atomic single
and parallel multi-call `<tool_call>` bursts with non-destructive newline peek rollback,
and stale-call cancellation.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import (
    create_attention_mask,
    create_ssm_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs

from duplex_inference import (
    FRAME_HZ,
    FRAME_S,
    RECOMMENDED_SPOKEN_SAMPLING,
    STREAM_PARTNER,
    STREAM_SELF,
    STREAM_SYSTEM,
    STREAM_TICK,
    STREAM_TOOL,
    TICK_SENTINEL,
    FrameStepOutput,
    ToolCall,
    ToolResponse,
    format_tool_response_xml,
    get_banned_post_tool_close_token_ids,
    get_banned_spoken_token_ids,
    get_banned_tool_burst_token_ids,
    normalize_tool_schema,
    parse_tool_call_xml,
    render_system_prefix,
)

# Layers kept unquantized in 4-bit MLX exports (matching CUDA FP8/INT4 exports).
MLX_SKIP_QUANT_SUFFIXES: tuple[str, ...] = ("in_proj_a", "in_proj_b")


def _rotate_half_mlx(x: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return mx.concatenate([-x2, x1], axis=-1)


def _apply_frame_rope(
    q: mx.array,
    k: mx.array,
    cos: mx.array,
    sin: mx.array,
) -> tuple[mx.array, mx.array]:
    """Apply exact Qwen3.5 partial RoPE on the first `rotary_dim` channels."""
    rotary_dim = cos.shape[-1]
    c = cos.astype(q.dtype)
    s = sin.astype(q.dtype)
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_out = mx.concatenate([(q_rot * c) + (_rotate_half_mlx(q_rot) * s), q_pass], axis=-1)
    k_out = mx.concatenate([(k_rot * c) + (_rotate_half_mlx(k_rot) * s), k_pass], axis=-1)
    return q_out, k_out


def _run_full_attention_with_frame_rope(
    attn: Any,
    x: mx.array,
    mask: Any,
    cache: KVCache | None,
    cos: mx.array,
    sin: mx.array,
) -> mx.array:
    """Run mlx-lm Qwen3NextAttention with Duplex-Text's exact per-token frame_pos RoPE."""
    B, L, _ = x.shape
    q_proj_output = attn.q_proj(x)
    queries, gate = mx.split(
        q_proj_output.reshape(B, L, attn.num_attention_heads, -1),
        2,
        axis=-1,
    )
    gate = gate.reshape(B, L, -1)

    keys = attn.k_proj(x)
    values = attn.v_proj(x)

    queries = attn.q_norm(queries).transpose(0, 2, 1, 3)
    keys = attn.k_norm(keys.reshape(B, L, attn.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
    values = values.reshape(B, L, attn.num_key_value_heads, -1).transpose(0, 2, 1, 3)

    queries, keys = _apply_frame_rope(queries, keys, cos, sin)
    if cache is not None:
        keys, values = cache.update_and_fetch(keys, values)

    output = scaled_dot_product_attention(
        queries, keys, values, cache=cache, scale=attn.scale, mask=mask
    )
    output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
    output = output * mx.sigmoid(gate)
    return attn.o_proj(output)


class EmitHeadMLX(nn.Module):
    """FP32 2-layer binary EmitHead matching PyTorch DuplexText0.emit_head."""

    def __init__(self, hidden_size: int, bottleneck: int = 512):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, bottleneck, bias=True)
        self.fc2 = nn.Linear(bottleneck, 1, bias=True)

    def __call__(self, h: mx.array) -> mx.array:
        x = h.astype(mx.float32)
        return self.fc2(nn.silu(self.fc1(x))).squeeze(-1)


def _sample_from_logits_np(
    logits_np: np.ndarray,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    rng: np.random.Generator | None = None,
) -> int:
    if temperature <= 0.0:
        return int(np.argmax(logits_np))
    scaled = logits_np.astype(np.float64) / float(temperature)
    if top_k > 0 and top_k < scaled.size:
        idx_k = np.argpartition(scaled, -top_k)[-top_k:]
        thresh = scaled[idx_k].min()
        scaled = np.where(scaled < thresh, -np.inf, scaled)
    finite_max = float(np.max(scaled))
    if not math.isfinite(finite_max):
        return int(np.argmax(logits_np))
    probs = np.exp(scaled - finite_max)
    probs /= probs.sum()
    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sp = probs[order]
        cum = np.cumsum(sp)
        keep = (cum - sp) <= top_p
        keep[0] = True
        sp = np.where(keep, sp, 0.0)
        sp /= sp.sum()
        gen = rng if rng is not None else np.random.default_rng()
        pick = int(gen.choice(len(sp), p=sp))
        return int(order[pick])
    gen = rng if rng is not None else np.random.default_rng()
    return int(gen.choice(len(probs), p=probs))


def _mlx_snapshot_linear_states(cache: list[Any]) -> list[tuple[int, Any, Any]]:
    snap: list[tuple[int, Any, Any]] = []
    for idx, c in enumerate(cache):
        if isinstance(c, ArraysCache):
            snap.append((idx, c[0], c[1]))
    return snap


def _mlx_restore_linear_states(cache: list[Any], snap: list[tuple[int, Any, Any]]) -> None:
    for idx, s0, s1 in snap:
        cache[idx][0] = s0
        cache[idx][1] = s1


def _mlx_trim_full_attn(cache: list[Any], n: int = 1) -> None:
    for c in cache:
        if isinstance(c, KVCache):
            c.trim(n)


def build_mlx_quant_predicate(quantize_embeddings: bool = True):
    """Return an mlx.nn.quantize class_predicate skipping small DeltaNet scalar gates."""

    def _pred(path: str, module: nn.Module) -> bool:
        if not hasattr(module, "to_quantized"):
            return False
        if any(path.endswith(sfx) for sfx in MLX_SKIP_QUANT_SUFFIXES):
            return False
        if isinstance(module, nn.Embedding):
            return quantize_embeddings
        return True

    return _pred


def _single_token_id(tokenizer: Any, text: str) -> int | None:
    ids = tokenizer.encode(text, add_special_tokens=False)
    return int(ids[0]) if len(ids) == 1 else None


class MLXDuplexText1:
    """Standalone MLX inference wrapper for Duplex-Text-1 on Apple Silicon (Metal) or Linux CPU."""

    def __init__(
        self,
        backbone: TextModel,
        tokenizer: Any,
        *,
        emit_bottleneck: int = 512,
    ):
        self.backbone = backbone
        self.tokenizer = tokenizer
        self.args = backbone.args
        self.hidden_size = int(self.args.hidden_size)
        self.head_dim = int(self.args.head_dim)
        self.rotary_dim = int(self.head_dim * float(self.args.partial_rotary_factor))
        self.rope_theta = float(self.args.rope_theta)
        self.inv_freq = 1.0 / (
            self.rope_theta ** (mx.arange(0, self.rotary_dim, 2, dtype=mx.float32) / float(self.rotary_dim))
        )

        self.partner_emb = mx.zeros((self.hidden_size,), dtype=mx.float32)
        self.self_emb = mx.zeros((self.hidden_size,), dtype=mx.float32)
        self.tool_emb = mx.zeros((self.hidden_size,), dtype=mx.float32)
        self.tick_emb = mx.zeros((self.hidden_size,), dtype=mx.float32)
        self.emit_head = EmitHeadMLX(self.hidden_size, bottleneck=emit_bottleneck)
        self.supports_tools = True

        self.banned_ids_no_tools = get_banned_spoken_token_ids(tokenizer, allow_tool_call=False)
        self.banned_ids_with_tools = get_banned_spoken_token_ids(tokenizer, allow_tool_call=True)
        self.banned_tool_burst_ids = get_banned_tool_burst_token_ids(tokenizer)
        self.banned_post_tool_close_ids = get_banned_post_tool_close_token_ids(tokenizer)
        self.tool_call_open_id = _single_token_id(tokenizer, "<tool_call>")
        self.tool_call_close_id = _single_token_id(tokenizer, "</tool_call>")
        self.newline_id = _single_token_id(tokenizer, "\n")
        self.im_end_id = _single_token_id(tokenizer, "<|im_end|>")

    def load_duplex_heads(self, heads_path: str | Path) -> None:
        tensors = mx.load(str(heads_path))
        self.partner_emb = tensors["partner_emb"].astype(mx.float32)
        self.self_emb = tensors["self_emb"].astype(mx.float32)
        if "tool_emb" in tensors:
            self.tool_emb = tensors["tool_emb"].astype(mx.float32)
        self.tick_emb = tensors["tick_emb"].astype(mx.float32)
        self.emit_head.fc1.weight = tensors["emit_head.net.0.weight"].astype(mx.float32)
        self.emit_head.fc1.bias = tensors["emit_head.net.0.bias"].astype(mx.float32)
        self.emit_head.fc2.weight = tensors["emit_head.net.2.weight"].astype(mx.float32)
        self.emit_head.fc2.bias = tensors["emit_head.net.2.bias"].astype(mx.float32)
        mx.eval(
            self.partner_emb,
            self.self_emb,
            self.tool_emb,
            self.tick_emb,
            self.emit_head.parameters(),
        )

    def build_inputs_embeds(self, input_ids: mx.array, stream_ids: mx.array) -> mx.array:
        safe_ids = mx.where(input_ids >= 0, input_ids, mx.zeros_like(input_ids))
        embeds = self.backbone.model.embed_tokens(safe_ids)
        dt = embeds.dtype
        is_partner = (stream_ids == STREAM_PARTNER)[..., None]
        is_self = (stream_ids == STREAM_SELF)[..., None]
        is_tick = (stream_ids == STREAM_TICK)[..., None]
        is_tool = (stream_ids == STREAM_TOOL)[..., None]
        embeds = mx.where(is_tick, self.tick_emb.astype(dt).reshape(1, 1, -1), embeds)
        embeds = embeds + is_partner.astype(dt) * self.partner_emb.astype(dt).reshape(1, 1, -1)
        embeds = embeds + is_self.astype(dt) * self.self_emb.astype(dt).reshape(1, 1, -1)
        embeds = embeds + is_tool.astype(dt) * self.tool_emb.astype(dt).reshape(1, 1, -1)
        return embeds

    def lm_head_logits(self, hidden: mx.array) -> mx.array:
        if self.args.tie_word_embeddings:
            return self.backbone.model.embed_tokens.as_linear(hidden)
        return self.backbone.lm_head(hidden)

    def forward_stream(
        self,
        input_ids: mx.array,
        stream_ids: mx.array,
        frame_pos: mx.array,
        *,
        cache: list[Any] | None = None,
    ) -> tuple[mx.array, list[Any]]:
        """Run one packed forward pass with exact frame_pos MRoPE across all 32 layers."""
        h = self.build_inputs_embeds(input_ids, stream_ids)
        if cache is None:
            cache = self.backbone.make_cache()

        freqs = frame_pos[:, :, None].astype(mx.float32) * self.inv_freq[None, None, :]
        cos = mx.concatenate([mx.cos(freqs), mx.cos(freqs)], axis=-1)[:, None, :, :]
        sin = mx.concatenate([mx.sin(freqs), mx.sin(freqs)], axis=-1)[:, None, :, :]

        m = self.backbone.model
        fa_mask = create_attention_mask(h, cache[m.fa_idx]) if m.fa_idx is not None else None
        ssm_mask = create_ssm_mask(h, cache[m.ssm_idx]) if m.ssm_idx is not None else None

        for layer, c in zip(m.layers, cache, strict=False):
            if layer.is_linear:
                r = layer.linear_attn(layer.input_layernorm(h), ssm_mask, c)
            else:
                r = _run_full_attention_with_frame_rope(
                    layer.self_attn, layer.input_layernorm(h), fa_mask, c, cos, sin
                )
            x = h + r
            h = x + layer.mlp(layer.post_attention_layernorm(x))

        h = m.norm(h)
        return h, cache

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str = "Trelis/Duplex-text-1",
        *,
        variant: str = "mlx-4bit",
        quantize_bits: int | None = None,
        group_size: int = 64,
        token: str | None = None,
    ) -> MLXDuplexText1:
        """Load Duplex-Text-1 into MLX from a pre-quantized `mlx-4bit/` export or BF16 weights.

        Args:
            repo_or_dir: Local directory (e.g. from `convert_mlx_4bit.py`) or HF repo ID.
            variant: `'mlx-4bit'` (downloads pre-converted `mlx-4bit/` subfolder if present) or `'bf16'`.
            quantize_bits: Optional on-the-fly quantization (e.g. `4` or `8`) when loading unquantized BF16.
            group_size: Group size for on-the-fly quantization (default `64`).
            token: Optional Hugging Face token.
        """
        from transformers import AutoTokenizer

        p = Path(repo_or_dir)
        variant_norm = variant.strip().lower()
        if p.exists():
            # Local directory: check if mlx-4bit/ subfolder exists when requested, else load directly.
            weight_dir = (p / variant_norm) if (variant_norm != "bf16" and (p / variant_norm / "config.json").exists()) else p
            heads_path = (
                weight_dir / "duplex_heads.safetensors"
                if (weight_dir / "duplex_heads.safetensors").exists()
                else p / "duplex_heads.safetensors"
            )
            dcfg_path = (
                weight_dir / "duplex_config.json"
                if (weight_dir / "duplex_config.json").exists()
                else p / "duplex_config.json"
            )
            tok_src = str(p if (p / "tokenizer.json").exists() else weight_dir)
            weight_files = sorted(weight_dir.glob("*.safetensors"))
            weight_files = [w for w in weight_files if w.name != "duplex_heads.safetensors"]
            cfg_path = weight_dir / "config.json"
        else:
            from huggingface_hub import HfApi, snapshot_download

            api = HfApi(token=token)
            siblings = {s.rfilename for s in api.model_info(repo_or_dir).siblings}
            use_sub = variant_norm if (variant_norm != "bf16" and f"{variant_norm}/config.json" in siblings) else ""
            if use_sub:
                allow = [f"{use_sub}/*", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "duplex_heads.safetensors", "duplex_config.json"]
            else:
                allow = ["config.json", "model*.safetensors", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "duplex_heads.safetensors", "duplex_config.json"]
            snap = Path(snapshot_download(repo_or_dir, allow_patterns=allow, token=token))
            weight_dir = (snap / use_sub) if use_sub else snap
            heads_path = (
                weight_dir / "duplex_heads.safetensors"
                if (weight_dir / "duplex_heads.safetensors").exists()
                else snap / "duplex_heads.safetensors"
            )
            dcfg_path = (
                weight_dir / "duplex_config.json"
                if (weight_dir / "duplex_config.json").exists()
                else snap / "duplex_config.json"
            )
            tok_src = str(snap)
            weight_files = sorted(w for w in weight_dir.glob("*.safetensors") if w.name != "duplex_heads.safetensors")
            cfg_path = weight_dir / "config.json"

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        dcfg = json.loads(dcfg_path.read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(tok_src, token=token)

        text_cfg = cfg.get("text_config", cfg)
        args = TextModelArgs.from_dict(text_cfg)
        backbone = TextModel(args)

        quant_cfg = cfg.get("quantization")
        if quant_cfg is not None:
            q_bits = int(quant_cfg.get("bits", 4))
            q_group = int(quant_cfg.get("group_size", 64))
            q_embed = bool(quant_cfg.get("quantize_embeddings", True))
            nn.quantize(
                backbone,
                group_size=q_group,
                bits=q_bits,
                class_predicate=build_mlx_quant_predicate(quantize_embeddings=q_embed),
            )

        raw_weights: dict[str, mx.array] = {}
        for wf in weight_files:
            raw_weights.update(mx.load(str(wf)))

        if quant_cfg is None:
            weights = backbone.sanitize(raw_weights)
        else:
            weights = {k: v for k, v in raw_weights.items() if "mtp." not in k}
        backbone.load_weights(list(weights.items()), strict=True)

        if quant_cfg is None and quantize_bits is not None:
            nn.quantize(
                backbone,
                group_size=group_size,
                bits=int(quantize_bits),
                class_predicate=build_mlx_quant_predicate(quantize_embeddings=True),
            )

        mx.eval(backbone.parameters())
        model = cls(backbone, tokenizer, emit_bottleneck=int(dcfg.get("emit_bottleneck", 512)))
        model.load_duplex_heads(heads_path)
        model.supports_tools = bool(dcfg.get("supports_tools", True))
        return model

    def new_streamer(
        self,
        system_prompt: str,
        *,
        tools: list[dict[str, Any]] | None = None,
        device: Any = None,
    ) -> MLXDuplexStreamer:
        del device  # MLX uses unified memory on Apple Silicon.
        st = MLXDuplexStreamer(self, tools=tools)
        st.prefill_system(render_system_prefix(self.tokenizer, system_prompt, tools=tools))
        return st


class MLXDuplexStreamer:
    """Live 80 ms frame-by-frame single-call streamer over MLXDuplexText1."""

    def __init__(self, model: MLXDuplexText1, *, tools: list[dict[str, Any]] | None = None):
        self.model = model
        self.tools = [normalize_tool_schema(t) for t in tools] if tools else None
        self.cache: list[Any] | None = None
        self.seq_pos = 0
        self.system_len = 0
        self.frame_idx = 0
        self._pending_self: tuple[int, int] | None = None
        self._seen_spoken_tokens: set[int] = set()
        self._call_seq = 0
        self.pending_call_ids: set[str] = set()
        self.cancelled_call_ids: set[str] = set()

    def cancel_pending_calls(self, call_ids: Iterable[str] | None = None) -> list[str]:
        targets = list(self.pending_call_ids) if call_ids is None else [str(c) for c in call_ids]
        cancelled: list[str] = []
        for cid in targets:
            if cid in self.pending_call_ids or cid not in self.cancelled_call_ids:
                self.pending_call_ids.discard(cid)
                self.cancelled_call_ids.add(cid)
                cancelled.append(cid)
        return cancelled

    def prefill_system(self, system_ids: list[int]) -> None:
        n = len(system_ids)
        ids = mx.array([system_ids], dtype=mx.int32)
        sids = mx.full((1, n), STREAM_SYSTEM, dtype=mx.int32)
        pos = mx.arange(n, dtype=mx.int32)[None, :]
        h, self.cache = self.model.forward_stream(ids, sids, pos, cache=None)
        mx.eval(h, *[c.state for c in self.cache])
        self.seq_pos = n
        self.system_len = n
        self.frame_idx = 0
        self._pending_self = None
        self._seen_spoken_tokens.clear()
        self._call_seq = 0
        self.pending_call_ids.clear()
        self.cancelled_call_ids.clear()

    def _feed_packed(self, token_ids: list[int], stream_ids: list[int], rope_positions: list[int]) -> mx.array:
        n = len(token_ids)
        ids = mx.array([token_ids], dtype=mx.int32)
        sids = mx.array([stream_ids], dtype=mx.int32)
        fpos = mx.array([rope_positions], dtype=mx.int32)
        h, self.cache = self.model.forward_stream(ids, sids, fpos, cache=self.cache)
        self.seq_pos += n
        return h[0, -1]

    def _feed(self, token_ids: list[int], stream_ids: list[int] | int, rope_pos: int) -> mx.array:
        n = len(token_ids)
        sids_list = [stream_ids] * n if isinstance(stream_ids, int) else list(stream_ids)
        return self._feed_packed(list(token_ids), sids_list, [rope_pos] * n)

    def flush_pending_self(self) -> None:
        if self._pending_self is not None:
            tok_id, prev_rp = self._pending_self
            self._pending_self = None
            h = self._feed_packed([tok_id], [STREAM_SELF], [prev_rp])
            mx.eval(h)

    def _decode_tool_burst(
        self,
        first_token: int,
        rp: int,
        *,
        max_tool_burst_tokens: int,
        allow_multi_call_burst: bool,
        max_calls_per_tick: int,
    ) -> list[int]:
        assert self.cache is not None
        emitted_burst = [first_token]
        hb = self._feed([first_token], STREAM_SELF, rp)
        calls_done = 0
        budget_left = max_tool_burst_tokens
        while budget_left > 0:
            bl = self.model.lm_head_logits(hb[None, :])[0].astype(mx.float32)
            mx.eval(bl)
            bl_np = np.array(bl, copy=True)
            for b in self.model.banned_tool_burst_ids:
                bl_np[b] = -np.inf
            nxt = int(np.argmax(bl_np))
            emitted_burst.append(nxt)
            hb = self._feed([nxt], STREAM_SELF, rp)
            budget_left -= 1
            if nxt != self.model.tool_call_close_id:
                continue
            calls_done += 1
            if not allow_multi_call_burst or calls_done >= max_calls_per_tick or budget_left < 4:
                break
            pl = self.model.lm_head_logits(hb[None, :])[0].astype(mx.float32)
            mx.eval(pl)
            pl_np = np.array(pl, copy=True)
            for b in self.model.banned_post_tool_close_ids:
                pl_np[b] = -np.inf
            peek = int(np.argmax(pl_np))
            if peek == self.model.tool_call_open_id:
                emitted_burst.append(peek)
                hb = self._feed([peek], STREAM_SELF, rp)
                budget_left -= 1
                continue
            if self.model.newline_id is not None and peek == self.model.newline_id:
                snap = _mlx_snapshot_linear_states(self.cache)
                prev_seq = self.seq_pos
                hb_nl = self._feed([peek], STREAM_SELF, rp)
                pl2 = self.model.lm_head_logits(hb_nl[None, :])[0].astype(mx.float32)
                mx.eval(pl2)
                pl2_np = np.array(pl2, copy=True)
                for b in self.model.banned_post_tool_close_ids:
                    pl2_np[b] = -np.inf
                peek2 = int(np.argmax(pl2_np))
                if peek2 == self.model.tool_call_open_id:
                    emitted_burst.extend([peek, peek2])
                    hb = self._feed([peek2], STREAM_SELF, rp)
                    budget_left -= 2
                    continue
                _mlx_restore_linear_states(self.cache, snap)
                _mlx_trim_full_attn(self.cache, 1)
                self.seq_pos = prev_seq
            break
        return emitted_burst

    def step(
        self,
        partner_tokens: list[int] | tuple[int, ...] = (),
        *,
        tool_tokens: list[int] | tuple[int, ...] = (),
        tool_responses: list[Any] | tuple[Any, ...] = (),
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        emit_bias: float = 0.0,
        force_emit: bool | None = None,
        pause_speech: bool = False,
        allow_tool_calls: bool | None = None,
        allow_multi_call_burst: bool = True,
        max_calls_per_tick: int = 4,
        max_tool_burst_tokens: int = 256,
        rng: np.random.Generator | None = None,
        generator: Any = None,
    ) -> FrameStepOutput:
        del generator  # PyTorch-style kwarg accepted for cross-backend call parity.
        rp = self.system_len + self.frame_idx

        ids: list[int] = []
        sids: list[int] = []
        rps: list[int] = []

        if self._pending_self is not None:
            prev_tok, prev_rp = self._pending_self
            self._pending_self = None
            ids.append(prev_tok)
            sids.append(STREAM_SELF)
            rps.append(prev_rp)

        if partner_tokens:
            pts = [int(t) for t in partner_tokens]
            ids.extend(pts)
            sids.extend([STREAM_PARTNER] * len(pts))
            rps.extend([rp] * len(pts))

        t_ids = [int(t) for t in tool_tokens]
        dropped_responses = 0
        for resp in tool_responses:
            if isinstance(resp, ToolResponse):
                if resp.call_id is not None:
                    cid = str(resp.call_id)
                    if cid in self.cancelled_call_ids:
                        dropped_responses += 1
                        continue
                    self.pending_call_ids.discard(cid)
                payload = resp.content
            else:
                payload = resp
            xml = format_tool_response_xml(payload)
            t_ids.extend(self.model.tokenizer.encode(xml, add_special_tokens=False))
        if t_ids:
            ids.extend(t_ids)
            sids.extend([STREAM_TOOL] * len(t_ids))
            rps.extend([rp] * len(t_ids))

        ids.append(TICK_SENTINEL)
        sids.append(STREAM_TICK)
        rps.append(rp)

        h = self._feed_packed(ids, sids, rps)
        emit_logit_arr = self.model.emit_head(h[None, :])[0]
        mx.eval(h, emit_logit_arr)
        emit_logit = float(emit_logit_arr.item()) + float(emit_bias)
        emit_prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, emit_logit))))

        if force_emit is None:
            u = float(rng.random()) if rng is not None else float(np.random.random())
            do_emit = u < emit_prob
        else:
            do_emit = bool(force_emit)

        emitted: int | None = None
        emitted_text = ""
        emitted_burst: list[int] | None = None
        tool_calls: list[ToolCall] = []
        raw_tool_xml = ""
        tool_malformed = False
        speech_paused = False

        if do_emit:
            tools_enabled = (
                bool(self.tools) and self.model.supports_tools
                if allow_tool_calls is None
                else bool(allow_tool_calls)
            )
            if pause_speech and not tools_enabled:
                speech_paused = True
            else:
                logits_arr = self.model.lm_head_logits(h[None, :])[0].astype(mx.float32)
                mx.eval(logits_arr)
                logits_np = np.array(logits_arr, copy=True)
                if presence_penalty > 0.0 and self._seen_spoken_tokens:
                    for st_id in self._seen_spoken_tokens:
                        logits_np[st_id] -= float(presence_penalty)
                banned = self.model.banned_ids_with_tools if tools_enabled else self.model.banned_ids_no_tools
                for b in banned:
                    logits_np[b] = -np.inf
                cand = _sample_from_logits_np(
                    logits_np, temperature=temperature, top_p=top_p, top_k=top_k, rng=rng
                )

                if tools_enabled and self.model.tool_call_open_id is not None and cand == self.model.tool_call_open_id:
                    emitted = cand
                    emitted_burst = self._decode_tool_burst(
                        emitted,
                        rp,
                        max_tool_burst_tokens=max_tool_burst_tokens,
                        allow_multi_call_burst=allow_multi_call_burst,
                        max_calls_per_tick=max_calls_per_tick,
                    )
                    raw_tool_xml = self.model.tokenizer.decode(emitted_burst, skip_special_tokens=False)
                    parsed_calls, tool_malformed = parse_tool_call_xml(raw_tool_xml)
                    tool_calls = []
                    for tc in parsed_calls:
                        self._call_seq += 1
                        cid = f"call_{self._call_seq}"
                        self.pending_call_ids.add(cid)
                        tool_calls.append(
                            ToolCall(
                                name=tc.name,
                                arguments=tc.arguments,
                                raw_xml=tc.raw_xml,
                                call_id=cid,
                            )
                        )
                    emitted_text = ""
                elif pause_speech:
                    speech_paused = True
                else:
                    emitted = cand
                    self._pending_self = (emitted, rp)
                    self._seen_spoken_tokens.add(emitted)
                    emitted_text = self.model.tokenizer.decode([emitted], skip_special_tokens=True)

        out = FrameStepOutput(
            frame_idx=self.frame_idx,
            emit_logit=emit_logit,
            emit_prob=emit_prob,
            emitted_token=emitted,
            emitted_text=emitted_text,
            emitted_tool_burst=emitted_burst,
            tool_calls=tool_calls,
            raw_tool_xml=raw_tool_xml,
            tool_call_malformed=tool_malformed,
            dropped_tool_responses=dropped_responses,
            speech_paused=speech_paused,
        )
        self.frame_idx += 1
        return out


__all__ = [
    "FRAME_HZ",
    "FRAME_S",
    "MLXDuplexStreamer",
    "MLXDuplexText1",
    "MLX_SKIP_QUANT_SUFFIXES",
    "RECOMMENDED_SPOKEN_SAMPLING",
    "build_mlx_quant_predicate",
]
