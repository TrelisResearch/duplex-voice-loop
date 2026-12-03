"""Self-contained single-call inference and 80 ms streaming library for Duplex-Text (0 and 1).

Zero external repository dependencies (requires only torch, transformers>=5.24, safetensors,
and huggingface_hub). Shipped inside the Hugging Face model repository (`Trelis/Duplex-text-0`
and `Trelis/Duplex-text-1`) for standalone single-call streaming inference.

Supports:
- Plain full-duplex conversation and native live tool calling (`STREAM_TOOL = 4`,
  atomic single-call and parallel multi-call `<tool_call>...</tool_call>` burst decoding at
  fixed `frame_pos`, asynchronous `<tool_response>...</tool_response>` injection, and stale
  tool-call cancellation).

Example:
    from duplex_inference import DuplexText1
    model = DuplexText1.from_pretrained("Trelis/Duplex-text-1", device="cuda")
    streamer = model.new_streamer("You are a helpful phone support agent.", tools=[...])
    out = streamer.step(partner_tokens=[])
    if out.tool_calls:
        # Execute tool asynchronously and pass tool_responses=[...] on a later frame.
        ...
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

FRAME_HZ = 12.5
FRAME_S = 1.0 / FRAME_HZ
STREAM_SYSTEM = 0
STREAM_PARTNER = 1
STREAM_TICK = 2
STREAM_SELF = 3
STREAM_TOOL = 4
TICK_SENTINEL = -1

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
TOOL_RESPONSE_OPEN = "<tool_response>"
TOOL_RESPONSE_CLOSE = "</tool_response>"

_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNCTION_BLOCK_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_BLOCK_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)

# Recommended Qwen3.5 non-thinking spoken sampling defaults (tool bursts always decode greedily).
RECOMMENDED_SPOKEN_SAMPLING: dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "presence_penalty": 0.0,
}


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    raw_xml: str = ""
    call_id: str | None = None


@dataclass(frozen=True)
class ToolResponse:
    """Optional structured tool response wrapper supporting stale-call cancellation by `call_id`."""

    content: Any
    call_id: str | None = None


def build_4d_position_ids(seq_pos: torch.Tensor, frame_pos: torch.Tensor) -> torch.Tensor:
    return torch.stack([seq_pos, frame_pos, frame_pos, frame_pos], dim=0)


def _single_token_id(tokenizer: Any, text: str) -> int | None:
    ids = tokenizer.encode(text, add_special_tokens=False)
    return int(ids[0]) if len(ids) == 1 else None


def get_banned_spoken_token_ids(
    tokenizer: Any, *, allow_tool_call: bool = False
) -> tuple[int, ...]:
    banned: set[int] = {int(i) for i in (getattr(tokenizer, "all_special_ids", None) or ())}
    tags = ["<think>", "</think>", "</tool_call>", "<tool_response>", "</tool_response>"]
    if not allow_tool_call:
        tags.append("<tool_call>")
    for tok in tags:
        tid = _single_token_id(tokenizer, tok)
        if tid is not None:
            banned.add(tid)
    return tuple(sorted(banned))


def get_banned_tool_burst_token_ids(tokenizer: Any) -> tuple[int, ...]:
    banned: set[int] = {int(i) for i in (getattr(tokenizer, "all_special_ids", None) or ())}
    for tok in ("<think>", "</think>", "<tool_call>", "<tool_response>", "</tool_response>"):
        tid = _single_token_id(tokenizer, tok)
        if tid is not None:
            banned.add(tid)
    return tuple(sorted(banned))


def get_banned_post_tool_close_token_ids(tokenizer: Any) -> tuple[int, ...]:
    """Tokens banned right after `</tool_call>` when peeking for a parallel follow-up `<tool_call>`.

    Keeps `<tool_call>`, newline, and `<|im_end|>` / EOS unmasked so the model cleanly chooses
    between continuing a parallel fan-out (`\\n<tool_call>` or `<tool_call>`) vs ending the burst.
    """
    banned: set[int] = set()
    for tok in ("<think>", "</think>", "</tool_call>", "<tool_response>", "</tool_response>"):
        tid = _single_token_id(tokenizer, tok)
        if tid is not None:
            banned.add(tid)
    return tuple(sorted(banned))


def _lowercase_schema_types(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: (v.lower() if k == "type" and isinstance(v, str) else _lowercase_schema_types(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_lowercase_schema_types(x) for x in obj]
    return obj


def normalize_tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        fn = dict(tool["function"])
    else:
        fn = {
            "name": str(tool["name"]),
            "description": str(tool.get("description") or ""),
            "parameters": tool.get("parameters") or {"type": "object", "properties": {}, "required": []},
        }
    fn["name"] = str(fn["name"])
    fn["description"] = str(fn.get("description") or "")
    params = _lowercase_schema_types(fn.get("parameters") or {"type": "object", "properties": {}, "required": []})
    if not isinstance(params, dict):
        params = {"type": "object", "properties": {}, "required": []}
    params.setdefault("type", "object")
    params.setdefault("properties", {})
    fn["parameters"] = params
    return {"type": "function", "function": fn}


def render_system_prefix(
    tokenizer: Any,
    system_prompt: str,
    tools: list[dict[str, Any]] | None = None,
) -> list[int]:
    norm_tools = [normalize_tool_schema(t) for t in tools] if tools else None
    if norm_tools and hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        sentinel = "__TRELIS_SYS_PREFIX_SENTINEL__"
        rendered = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": sentinel},
            ],
            tools=norm_tools,
            tokenize=False,
            add_generation_prompt=False,
        )
        marker = f"<|im_start|>user\n{sentinel}"
        idx = rendered.find(marker)
        if idx < 0:
            raise ValueError(f"Could not locate user sentinel in rendered Qwen3.5 template: {rendered[-120:]!r}")
        return list(tokenizer.encode(rendered[:idx], add_special_tokens=False))
    if norm_tools:
        tools_blob = "\n".join(json.dumps(t, ensure_ascii=False) for t in norm_tools)
        body = (
            "# Tools\n\nYou have access to the following functions:\n\n"
            f"<tools>\n{tools_blob}\n</tools>\n\n{system_prompt}"
        )
        return list(tokenizer.encode(f"<|im_start|>system\n{body}<|im_end|>\n", add_special_tokens=False))
    return list(tokenizer.encode(f"<|im_start|>system\n{system_prompt}<|im_end|>\n", add_special_tokens=False))


def format_tool_response_xml(content: Any) -> str:
    body = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    return f"{TOOL_RESPONSE_OPEN}\n{body}\n{TOOL_RESPONSE_CLOSE}"


def _coerce_arg_value(raw: str, prop_schema: dict[str, Any] | None) -> Any:
    text = raw.strip()
    ptype = str((prop_schema or {}).get("type", "")).lower()
    if ptype == "string":
        return text
    if ptype == "boolean":
        low = text.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        return text
    if ptype == "integer":
        try:
            return int(text)
        except ValueError:
            try:
                fval = float(text)
                if fval.is_integer():
                    return int(fval)
            except ValueError:
                pass
            return text
    if ptype == "number":
        try:
            return float(text)
        except ValueError:
            return text
    if ptype in {"object", "array"}:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    if text in {"true", "false", "null"} or (text and text[0] in "[{"):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    return text


def parse_tool_call_xml(
    text: str, tools: list[dict[str, Any]] | None = None
) -> tuple[list[ToolCall], bool]:
    """Parse one or more Qwen3.5 `<tool_call>...</tool_call>` blocks into structured ToolCalls."""
    schema_by_name: dict[str, dict[str, Any]] = {}
    for t in tools or ():
        nt = normalize_tool_schema(t)
        fn = nt["function"]
        schema_by_name[fn["name"]] = (fn.get("parameters") or {}).get("properties") or {}

    open_count = text.count(TOOL_CALL_OPEN)
    close_count = text.count(TOOL_CALL_CLOSE)
    malformed = open_count != close_count
    calls: list[ToolCall] = []
    matches = list(_TOOL_CALL_BLOCK_RE.finditer(text))
    if open_count > 0 and len(matches) != open_count:
        malformed = True

    for m in matches:
        inner = m.group(1)
        fn_matches = list(_FUNCTION_BLOCK_RE.finditer(inner))
        if not fn_matches:
            try:
                jobj = json.loads(inner)
                if isinstance(jobj, dict) and isinstance(jobj.get("name"), str):
                    jargs = jobj.get("arguments") or {}
                    if isinstance(jargs, str):
                        jargs = json.loads(jargs)
                    if isinstance(jargs, dict):
                        calls.append(ToolCall(name=jobj["name"], arguments=jargs, raw_xml=m.group(0)))
                        continue
            except (json.JSONDecodeError, TypeError, ValueError):
                malformed = True
                continue
            malformed = True
            continue
        for fm in fn_matches:
            name = fm.group(1).strip()
            body = fm.group(2)
            props = schema_by_name.get(name, {})
            args: dict[str, Any] = {}
            for pm in _PARAM_BLOCK_RE.finditer(body):
                pname = pm.group(1).strip()
                args[pname] = _coerce_arg_value(pm.group(2), props.get(pname))
            leftover = _PARAM_BLOCK_RE.sub("", body).strip()
            if leftover:
                malformed = True
            calls.append(ToolCall(name=name, arguments=args, raw_xml=m.group(0)))
    return calls, malformed


class EmitHead(nn.Module):
    def __init__(self, hidden_size: int, bottleneck: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h).squeeze(-1)


@dataclass
class FrameStepOutput:
    frame_idx: int
    emit_logit: float
    emit_prob: float
    emitted_token: int | None
    emitted_text: str = ""
    emitted_tool_burst: list[int] | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_tool_xml: str = ""
    tool_call_malformed: bool = False
    dropped_tool_responses: int = 0
    speech_paused: bool = False


def _sample_from_logits(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    generator: torch.Generator | None = None,
) -> int:
    if temperature <= 0.0:
        return int(logits.argmax().item())
    scaled = logits / temperature
    if top_k > 0 and top_k < scaled.numel():
        topv, _ = torch.topk(scaled, top_k)
        scaled = scaled.masked_fill(scaled < topv[-1], -float("inf"))
    probs = F.softmax(scaled, dim=-1)
    if 0.0 < top_p < 1.0:
        sp, sidx = torch.sort(probs, descending=True)
        cum = torch.cumsum(sp, dim=-1)
        sp = sp.masked_fill(cum - sp > top_p, 0.0)
        sp = sp / sp.sum()
        pick = int(torch.multinomial(sp.cpu(), 1, generator=generator).item())
        return int(sidx[pick].item())
    return int(torch.multinomial(probs.cpu(), 1, generator=generator).item())


# ---------------------------------------------------------------------------
# Hybrid Qwen3.5 DynamicCache helpers (8 full-attention + 24 Gated DeltaNet)
# ---------------------------------------------------------------------------


def _is_full_attn_cache_layer(layer: Any) -> bool:
    return hasattr(layer, "keys") and hasattr(layer, "values")


def _is_linear_attn_cache_layer(layer: Any) -> bool:
    return hasattr(layer, "conv_states") and hasattr(layer, "recurrent_states")


def _cache_snapshot_linear_states(cache: Any) -> list[tuple[int, torch.Tensor | None, torch.Tensor | None]]:
    snap: list[tuple[int, torch.Tensor | None, torch.Tensor | None]] = []
    for idx, layer in enumerate(getattr(cache, "layers", ())):
        if _is_linear_attn_cache_layer(layer):
            cs = layer.conv_states.get(0)
            rs = layer.recurrent_states.get(0)
            snap.append((idx, cs.clone() if cs is not None else None, rs.clone() if rs is not None else None))
    return snap


def _cache_restore_linear_states(
    cache: Any, snap: list[tuple[int, torch.Tensor | None, torch.Tensor | None]]
) -> None:
    for idx, cs, rs in snap:
        layer = cache.layers[idx]
        if cs is not None and layer.conv_states.get(0) is not None:
            layer.conv_states[0].copy_(cs)
        if rs is not None and layer.recurrent_states.get(0) is not None:
            layer.recurrent_states[0].copy_(rs)


def _cache_crop_full_attn(cache: Any, tokens_to_remove: int) -> None:
    """Remove trailing tokens ONLY from full-attention DynamicLayers (DeltaNet layers stay intact)."""
    if tokens_to_remove == 0 or cache is None:
        return
    n_drop = abs(int(tokens_to_remove))
    for layer in getattr(cache, "layers", ()):
        if _is_full_attn_cache_layer(layer) and getattr(layer, "is_initialized", False) and layer.keys is not None and layer.keys.numel() > 0:
            layer.keys = layer.keys[..., :-n_drop, :].contiguous()
            layer.values = layer.values[..., :-n_drop, :].contiguous()


class DuplexText0(nn.Module):
    """Standalone merged Qwen3.5-4B asymmetric 80 ms full-duplex text model (v0 & v1 with tools)."""

    def __init__(self, base_lm: nn.Module, tokenizer: Any, emit_bottleneck: int = 512):
        super().__init__()
        self.backbone = base_lm
        self.tokenizer = tokenizer
        self.banned_token_ids = get_banned_spoken_token_ids(tokenizer, allow_tool_call=False)
        self.banned_tool_spoken_ids = get_banned_spoken_token_ids(tokenizer, allow_tool_call=True)
        self.banned_tool_burst_ids = get_banned_tool_burst_token_ids(tokenizer)
        self.banned_post_tool_close_ids = get_banned_post_tool_close_token_ids(tokenizer)
        self.tool_call_open_id = _single_token_id(tokenizer, TOOL_CALL_OPEN)
        self.tool_call_close_id = _single_token_id(tokenizer, TOOL_CALL_CLOSE)
        self.newline_id = _single_token_id(tokenizer, "\n")
        hidden_size = int(base_lm.config.hidden_size)
        self.partner_emb = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32), requires_grad=False)
        self.self_emb = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32), requires_grad=False)
        self.tool_emb = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32), requires_grad=False)
        self.tick_emb = nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32), requires_grad=False)
        self.emit_head = EmitHead(hidden_size, bottleneck=emit_bottleneck)
        self.supports_tools = False

    @property
    def text_model(self) -> nn.Module:
        return self.backbone.model

    @property
    def embed_tokens(self) -> nn.Embedding:
        return self.text_model.embed_tokens

    @property
    def lm_head(self) -> nn.Linear:
        return self.backbone.lm_head

    def build_inputs_embeds(self, input_ids: torch.Tensor, stream_ids: torch.Tensor) -> torch.Tensor:
        embeds = self.embed_tokens(input_ids.clamp(min=0))
        dt = embeds.dtype
        is_partner = (stream_ids == STREAM_PARTNER).unsqueeze(-1)
        is_self = (stream_ids == STREAM_SELF).unsqueeze(-1)
        is_tick = (stream_ids == STREAM_TICK).unsqueeze(-1)
        is_tool = (stream_ids == STREAM_TOOL).unsqueeze(-1)
        embeds = torch.where(is_tick, self.tick_emb.to(dt).view(1, 1, -1), embeds)
        embeds = embeds + is_partner.to(dt) * self.partner_emb.to(dt).view(1, 1, -1)
        embeds = embeds + is_self.to(dt) * self.self_emb.to(dt).view(1, 1, -1)
        embeds = embeds + is_tool.to(dt) * self.tool_emb.to(dt).view(1, 1, -1)
        return embeds

    @torch.inference_mode()
    def forward_stream(
        self,
        input_ids: torch.Tensor,
        stream_ids: torch.Tensor,
        frame_pos: torch.Tensor,
        *,
        seq_pos: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache: Any = None,
        use_cache: bool = True,
    ):
        embeds = self.build_inputs_embeds(input_ids, stream_ids)
        pos4 = build_4d_position_ids(seq_pos, frame_pos)
        return self.text_model(
            inputs_embeds=embeds,
            attention_mask=attention_mask,
            position_ids=pos4,
            cache=cache,
            use_cache=use_cache,
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str,
        *,
        variant: str = "bf16",
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
        use_kernels: bool = True,
        token: str | None = None,
    ) -> DuplexText0:
        """Load Duplex-Text-0 or Duplex-Text-1 from a Hugging Face repo or local directory.

        Args:
            repo_or_dir: Hugging Face repo ID (e.g. ``"Trelis/Duplex-text-1"``) or local path.
            variant: Precision variant: ``"bf16"`` (root), ``"fp8"`` (``fp8/`` subfolder),
                or ``"int4"`` (``int4/`` subfolder). Only the requested precision weights plus
                root tokenizer and FP32 ``duplex_heads.safetensors`` are downloaded.
            dtype: Compute dtype for BF16/FP8 backbones.
            device: Target device (e.g. ``"cuda"``, ``"cuda:0"``, or ``"cpu"`` for BF16 preload).
            use_kernels: Enable Hugging Face ``kernels`` dispatch when installed on CUDA.
            token: Optional Hugging Face authentication token.
        """
        from safetensors.torch import load_file
        from transformers import AutoTokenizer
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

        variant_norm = variant.strip().lower()
        if variant_norm not in {"bf16", "fp8", "int4"}:
            raise ValueError(f"Unsupported variant {variant!r}; expected one of 'bf16', 'fp8', 'int4'")

        p = Path(repo_or_dir)
        if p.exists():
            heads_path = p / "duplex_heads.safetensors"
            cfg_path = p / "duplex_config.json"
            backbone_src = str(p if variant_norm == "bf16" else (p / variant_norm))
            subfolder = ""
        else:
            from huggingface_hub import hf_hub_download

            heads_path = Path(hf_hub_download(repo_or_dir, "duplex_heads.safetensors", token=token))
            cfg_path = Path(hf_hub_download(repo_or_dir, "duplex_config.json", token=token))
            backbone_src = repo_or_dir
            subfolder = "" if variant_norm == "bf16" else variant_norm

        dcfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(repo_or_dir, token=token)

        dev_str = str(device)
        is_cuda = dev_str.startswith("cuda")
        if is_cuda and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        load_kwargs: dict[str, Any] = {"token": token}
        if subfolder:
            load_kwargs["subfolder"] = subfolder
        if variant_norm in {"bf16", "fp8"}:
            load_kwargs["dtype"] = dtype
        if variant_norm in {"fp8", "int4"} and is_cuda:
            load_kwargs["device_map"] = {"": dev_str}
        if use_kernels and is_cuda:
            try:
                import kernels as _kernels  # noqa: F401

                load_kwargs["use_kernels"] = True
            except ImportError:
                pass

        base_lm = Qwen3_5ForCausalLM.from_pretrained(backbone_src, **load_kwargs)
        model = cls(base_lm, tokenizer, emit_bottleneck=int(dcfg.get("emit_bottleneck", 512)))
        tensors = load_file(str(heads_path), device="cpu")
        with torch.no_grad():
            model.partner_emb.copy_(tensors["partner_emb"])
            model.self_emb.copy_(tensors["self_emb"])
            if "tool_emb" in tensors:
                model.tool_emb.copy_(tensors["tool_emb"])
            model.tick_emb.copy_(tensors["tick_emb"])
        emit_sd = {
            k.removeprefix("emit_head."): v
            for k, v in tensors.items()
            if k.startswith("emit_head.")
        }
        model.emit_head.load_state_dict(emit_sd)
        model.supports_tools = bool(dcfg.get("supports_tools", "tool_emb" in tensors))
        if variant_norm == "bf16":
            model.to(device)
        else:
            target_dev = next(base_lm.parameters()).device
            model.partner_emb.data = model.partner_emb.data.to(target_dev)
            model.self_emb.data = model.self_emb.data.to(target_dev)
            model.tool_emb.data = model.tool_emb.data.to(target_dev)
            model.tick_emb.data = model.tick_emb.data.to(target_dev)
            model.emit_head.to(target_dev)
        model.eval()
        return model

    def new_streamer(
        self,
        system_prompt: str,
        *,
        tools: list[dict[str, Any]] | None = None,
        device: str | torch.device | None = None,
    ) -> DuplexStreamer:
        dev = torch.device(device) if device is not None else next(self.parameters()).device
        st = DuplexStreamer(self, dev, tools=tools)
        st.prefill_system(render_system_prefix(self.tokenizer, system_prompt, tools=tools))
        return st


DuplexText1 = DuplexText0


class DuplexStreamer:
    """Live 80 ms frame-by-frame single-call streamer over a merged DuplexText instance.

    Uses deferred-self packing for spoken tokens: any single spoken token emitted on frame ``f``
    is held and packed at the front of frame ``f + 1``'s single forward pass with its exact
    frame ``f`` position IDs. Atomic ``<tool_call>...</tool_call>`` bursts (single or parallel
    multi-call) decode greedily at fixed ``frame_pos`` in the same tick with zero 80 ms inter-token
    delay.
    """

    def __init__(
        self,
        model: DuplexText0,
        device: torch.device,
        *,
        tools: list[dict[str, Any]] | None = None,
    ):
        self.model = model
        self.device = device
        self.tools = [normalize_tool_schema(t) for t in tools] if tools else None
        self.cache: Any = None
        self.seq_pos = 0
        self.system_len = 0
        self.frame_idx = 0
        self._pending_self: tuple[int, int] | None = None
        self._seen_spoken_tokens: set[int] = set()
        self._call_seq = 0
        self.pending_call_ids: set[str] = set()
        self.cancelled_call_ids: set[str] = set()

    def cancel_pending_calls(self, call_ids: Iterable[str] | None = None) -> list[str]:
        """Mark pending tool calls cancelled so late `ToolResponse(call_id=...)` payloads are dropped."""
        targets = list(self.pending_call_ids) if call_ids is None else [str(c) for c in call_ids]
        cancelled: list[str] = []
        for cid in targets:
            if cid in self.pending_call_ids or cid not in self.cancelled_call_ids:
                self.pending_call_ids.discard(cid)
                self.cancelled_call_ids.add(cid)
                cancelled.append(cid)
        return cancelled

    @torch.inference_mode()
    def prefill_system(self, system_ids: list[int]) -> None:
        n = len(system_ids)
        ids = torch.tensor([system_ids], dtype=torch.long, device=self.device)
        sids = torch.full((1, n), STREAM_SYSTEM, dtype=torch.long, device=self.device)
        pos = torch.arange(n, dtype=torch.long, device=self.device).unsqueeze(0)
        out = self.model.forward_stream(ids, sids, pos, seq_pos=pos, cache=None, use_cache=True)
        self.cache = out.cache if hasattr(out, "cache") else out.past_key_values
        self.seq_pos = n
        self.system_len = n
        self.frame_idx = 0
        self._pending_self = None
        self._seen_spoken_tokens.clear()
        self._call_seq = 0
        self.pending_call_ids.clear()
        self.cancelled_call_ids.clear()

    @torch.inference_mode()
    def prefill_history(
        self,
        system_ids: list[int],
        partner_events: list[tuple[int, int]],
        self_events: list[tuple[int, int]],
        n_frames: int,
        *,
        tool_events: list[tuple[int, int]] | None = None,
        self_bursts: dict[int, list[int]] | None = None,
    ) -> None:
        """Prefill system prompt plus `n_frames` past frames in one batched pass for stateless replay."""
        if n_frames <= 0:
            self.prefill_system(system_ids)
            return
        p_by_f: dict[int, list[int]] = {}
        for f, tid in partner_events:
            if 0 <= f < n_frames:
                p_by_f.setdefault(int(f), []).append(int(tid))
        t_by_f: dict[int, list[int]] = {}
        for f, tid in (tool_events or ()):
            if 0 <= f < n_frames:
                t_by_f.setdefault(int(f), []).append(int(tid))
        s_by_f: dict[int, int] = {}
        for f, tid in self_events:
            if 0 <= f < n_frames and int(f) not in s_by_f:
                s_by_f[int(f)] = int(tid)
        b_by_f = self_bursts or {}

        sys_len = len(system_ids)
        ids: list[int] = list(system_ids)
        sids: list[int] = [STREAM_SYSTEM] * sys_len
        fpos: list[int] = list(range(sys_len))
        for f in range(n_frames):
            rp = sys_len + f
            for pt in p_by_f.get(f, ()):
                ids.append(pt)
                sids.append(STREAM_PARTNER)
                fpos.append(rp)
            for tt in t_by_f.get(f, ()):
                ids.append(tt)
                sids.append(STREAM_TOOL)
                fpos.append(rp)
            burst = b_by_f.get(f)
            st = s_by_f.get(f)
            ids.append(TICK_SENTINEL)
            sids.append(STREAM_TICK)
            fpos.append(rp)
            if burst:
                for bt in burst:
                    ids.append(int(bt))
                    sids.append(STREAM_SELF)
                    fpos.append(rp)
            elif st is not None:
                ids.append(st)
                sids.append(STREAM_SELF)
                fpos.append(rp)

        total_len = len(ids)
        t_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        t_sids = torch.tensor([sids], dtype=torch.long, device=self.device)
        t_fpos = torch.tensor([fpos], dtype=torch.long, device=self.device)
        t_spos = torch.arange(total_len, dtype=torch.long, device=self.device).unsqueeze(0)
        out = self.model.forward_stream(t_ids, t_sids, t_fpos, seq_pos=t_spos, cache=None, use_cache=True)
        self.cache = out.cache if hasattr(out, "cache") else out.past_key_values
        self.seq_pos = total_len
        self.system_len = sys_len
        self.frame_idx = n_frames
        self._pending_self = None
        self._seen_spoken_tokens.clear()
        self._call_seq = 0
        self.pending_call_ids.clear()
        self.cancelled_call_ids.clear()

    @torch.inference_mode()
    def _feed_packed(self, token_ids: list[int], stream_ids: list[int], rope_positions: list[int]) -> torch.Tensor:
        n = len(token_ids)
        ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        sids = torch.tensor([stream_ids], dtype=torch.long, device=self.device)
        fpos = torch.tensor([rope_positions], dtype=torch.long, device=self.device)
        spos = torch.arange(self.seq_pos, self.seq_pos + n, dtype=torch.long, device=self.device).unsqueeze(0)
        out = self.model.forward_stream(ids, sids, fpos, seq_pos=spos, cache=self.cache, use_cache=True)
        self.cache = out.cache if hasattr(out, "cache") else out.past_key_values
        self.seq_pos += n
        return out.last_hidden_state[0, -1]

    @torch.inference_mode()
    def _feed(self, token_ids: list[int], stream_ids: list[int] | int, rope_pos: int) -> torch.Tensor:
        n = len(token_ids)
        sids_list = [stream_ids] * n if isinstance(stream_ids, int) else list(stream_ids)
        return self._feed_packed(list(token_ids), sids_list, [rope_pos] * n)

    @torch.inference_mode()
    def flush_pending_self(self) -> None:
        """Flush any deferred self token into the KV/DeltaNet cache."""
        if self._pending_self is not None:
            tok_id, prev_rp = self._pending_self
            self._pending_self = None
            self._feed_packed([tok_id], [STREAM_SELF], [prev_rp])

    @torch.inference_mode()
    def _decode_tool_burst(
        self,
        first_token: int,
        rp: int,
        *,
        max_tool_burst_tokens: int,
        allow_multi_call_burst: bool,
        max_calls_per_tick: int,
    ) -> list[int]:
        """Greedily decode one or more atomic `<tool_call>...</tool_call>` blocks at fixed `rp`."""
        emitted_burst = [first_token]
        hb = self._feed([first_token], STREAM_SELF, rp)
        calls_done = 0
        budget_left = max_tool_burst_tokens
        while budget_left > 0:
            bl = self.model.lm_head(hb.unsqueeze(0))[0].float()
            for b in self.model.banned_tool_burst_ids:
                bl[b] = -float("inf")
            nxt = int(bl.argmax().item())
            emitted_burst.append(nxt)
            hb = self._feed([nxt], STREAM_SELF, rp)
            budget_left -= 1
            if nxt != self.model.tool_call_close_id:
                continue
            calls_done += 1
            if not allow_multi_call_burst or calls_done >= max_calls_per_tick or budget_left < 4:
                break
            # Peek right after `</tool_call>` for a parallel `<tool_call>` or `\n<tool_call>` without leaking tokens.
            pl = self.model.lm_head(hb.unsqueeze(0))[0].float()
            for b in self.model.banned_post_tool_close_ids:
                pl[b] = -float("inf")
            peek = int(pl.argmax().item())
            if peek == self.model.tool_call_open_id:
                emitted_burst.append(peek)
                hb = self._feed([peek], STREAM_SELF, rp)
                budget_left -= 1
                continue
            if self.model.newline_id is not None and peek == self.model.newline_id:
                snap = _cache_snapshot_linear_states(self.cache)
                prev_seq = self.seq_pos
                hb_nl = self._feed([peek], STREAM_SELF, rp)
                pl2 = self.model.lm_head(hb_nl.unsqueeze(0))[0].float()
                for b in self.model.banned_post_tool_close_ids:
                    pl2[b] = -float("inf")
                peek2 = int(pl2.argmax().item())
                if peek2 == self.model.tool_call_open_id:
                    emitted_burst.extend([peek, peek2])
                    hb = self._feed([peek2], STREAM_SELF, rp)
                    budget_left -= 2
                    continue
                _cache_restore_linear_states(self.cache, snap)
                _cache_crop_full_attn(self.cache, -1)
                self.seq_pos = prev_seq
            break
        return emitted_burst

    @torch.inference_mode()
    def step(
        self,
        partner_tokens: list[int] | tuple[int, ...] = (),
        *,
        tool_tokens: list[int] | tuple[int, ...] = (),
        tool_responses: list[Any] | tuple[Any, ...] = (),
        force_emit: bool | None = None,
        pause_speech: bool = False,
        temperature: float = 0.8,
        top_p: float = 0.95,
        top_k: int = 0,
        presence_penalty: float = 0.0,
        emit_bias: float = 0.0,
        return_topk: int = 0,
        max_tool_burst_tokens: int = 256,
        allow_multi_call_burst: bool = True,
        max_calls_per_tick: int = 4,
        generator: torch.Generator | None = None,
    ) -> FrameStepOutput:
        rp = self.system_len + self.frame_idx
        ids: list[int] = []
        sids: list[int] = []
        fpos: list[int] = []
        if self._pending_self is not None:
            prev_tok, prev_rp = self._pending_self
            self._pending_self = None
            ids.append(prev_tok)
            sids.append(STREAM_SELF)
            fpos.append(prev_rp)
        if partner_tokens:
            for pt in partner_tokens:
                ids.append(int(pt))
                sids.append(STREAM_PARTNER)
                fpos.append(rp)

        resolved_tool_tokens: list[int] = [int(t) for t in tool_tokens]
        dropped_resps = 0
        for resp in tool_responses:
            if isinstance(resp, ToolResponse):
                if resp.call_id is not None and resp.call_id in self.cancelled_call_ids:
                    dropped_resps += 1
                    continue
                if resp.call_id is not None:
                    self.pending_call_ids.discard(resp.call_id)
                payload = resp.content
            else:
                payload = resp
            xml_resp = format_tool_response_xml(payload)
            resolved_tool_tokens.extend(int(t) for t in self.model.tokenizer.encode(xml_resp, add_special_tokens=False))
        if resolved_tool_tokens:
            for tt in resolved_tool_tokens:
                ids.append(tt)
                sids.append(STREAM_TOOL)
                fpos.append(rp)

        ids.append(TICK_SENTINEL)
        sids.append(STREAM_TICK)
        fpos.append(rp)

        h_tick = self._feed_packed(ids, sids, fpos)

        emit_logit = float(self.model.emit_head(h_tick.float().unsqueeze(0))[0].item())
        emit_prob = 1.0 / (1.0 + math.exp(-(emit_logit + emit_bias)))
        if force_emit is not None:
            do_emit = bool(force_emit)
        else:
            u = float(torch.rand(1, device="cpu", generator=generator).item())
            do_emit = u < emit_prob

        allow_tools = bool(self.tools) and self.model.tool_call_open_id is not None and self.model.tool_call_close_id is not None
        banned_ids = self.model.banned_tool_spoken_ids if allow_tools else self.model.banned_token_ids

        emitted: int | None = None
        emitted_text = ""
        emitted_burst: list[int] | None = None
        parsed_calls: list[ToolCall] = []
        raw_tool_xml = ""
        tool_malformed = False
        speech_paused = False
        topk_tokens: list[tuple[str, float]] = []

        need_logits = return_topk > 0 or (do_emit and (not pause_speech or allow_tools))
        if need_logits:
            logits = self.model.lm_head(h_tick.unsqueeze(0))[0].float()
            if presence_penalty > 0.0 and self._seen_spoken_tokens:
                for st in self._seen_spoken_tokens:
                    if st != self.model.tool_call_open_id:
                        logits[st] -= presence_penalty
            for b in banned_ids:
                logits[b] = -float("inf")
            if return_topk > 0:
                probs_raw = F.softmax(logits, dim=-1)
                vals, idxs = torch.topk(probs_raw, k=min(return_topk, logits.shape[-1]))
                topk_tokens = [
                    (self.model.tokenizer.decode([int(i.item())], skip_special_tokens=False), round(float(v.item()), 4))
                    for v, i in zip(vals, idxs, strict=False)
                ]
            if do_emit:
                cand = _sample_from_logits(
                    logits,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    generator=generator,
                )
                if allow_tools and cand == self.model.tool_call_open_id:
                    emitted = cand
                    emitted_burst = self._decode_tool_burst(
                        emitted,
                        rp,
                        max_tool_burst_tokens=max_tool_burst_tokens,
                        allow_multi_call_burst=allow_multi_call_burst,
                        max_calls_per_tick=max_calls_per_tick,
                    )
                    raw_tool_xml = self.model.tokenizer.decode(emitted_burst, skip_special_tokens=False)
                    raw_calls, tool_malformed = parse_tool_call_xml(raw_tool_xml, tools=self.tools)
                    for tc in raw_calls:
                        self._call_seq += 1
                        cid = f"call_{self._call_seq}"
                        self.pending_call_ids.add(cid)
                        parsed_calls.append(ToolCall(name=tc.name, arguments=tc.arguments, raw_xml=tc.raw_xml, call_id=cid))
                elif pause_speech:
                    speech_paused = True
                else:
                    emitted = cand
                    self._seen_spoken_tokens.add(emitted)
                    self._pending_self = (emitted, rp)
                    emitted_text = self.model.tokenizer.decode([emitted], skip_special_tokens=True)
        elif do_emit and pause_speech:
            speech_paused = True

        cur_f = self.frame_idx
        self.frame_idx += 1
        out = FrameStepOutput(
            frame_idx=cur_f,
            emit_logit=emit_logit,
            emit_prob=emit_prob,
            emitted_token=emitted,
            emitted_text=emitted_text,
            emitted_tool_burst=emitted_burst,
            tool_calls=parsed_calls,
            raw_tool_xml=raw_tool_xml,
            tool_call_malformed=tool_malformed,
            dropped_tool_responses=dropped_resps,
            speech_paused=speech_paused,
        )
        if topk_tokens:
            out.topk = topk_tokens  # type: ignore[attr-defined]
        return out


def pace_text_to_frames(
    text: str, tokenizer: Any, start_frame: int = 0, sec_per_word: float = 0.28
) -> tuple[dict[int, list[int]], int]:
    """Map plain text onto realistic 80 ms speech frames for partner injection."""
    words = text.strip().split()
    if not words:
        return {}, start_frame
    by_f: dict[int, list[int]] = {}
    cur_f = start_frame
    for i, w in enumerate(words):
        piece = w if i == 0 else f" {w}"
        tids = tokenizer.encode(piece, add_special_tokens=False)
        for j, tid in enumerate(tids):
            f = cur_f + j
            by_f.setdefault(f, []).append(int(tid))
        cur_f += max(len(tids), round(sec_per_word * FRAME_HZ))
    return by_f, cur_f + 2


@torch.inference_mode()
def run_self_play(
    model: DuplexText0,
    sys_prompt_a: str,
    sys_prompt_b: str,
    opening_b_text: str = "",
    *,
    duration_s: float = 24.0,
    temperature: float = 0.8,
    top_p: float = 0.95,
    emit_bias: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Run two independent DuplexText instances facing each other with a 1-frame (80 ms) lag."""
    sa = model.new_streamer(sys_prompt_a)
    sb = model.new_streamer(sys_prompt_b)
    gen_a = torch.Generator(device="cpu").manual_seed(seed)
    gen_b = torch.Generator(device="cpu").manual_seed(seed + 100_003)

    open_b, open_end = pace_text_to_frames(opening_b_text, model.tokenizer, start_frame=2)
    n_frames = max(open_end + 25, round(duration_s * FRAME_HZ))

    events_a: list[tuple[int, int]] = []
    events_b: list[tuple[int, int]] = []
    probs_a: list[float] = []
    probs_b: list[float] = []
    prev_a: list[int] = []
    prev_b: list[int] = []

    for f in range(n_frames):
        if f < open_end:
            p_for_a = prev_b
            out_a = sa.step(
                p_for_a,
                temperature=temperature,
                top_p=top_p,
                emit_bias=emit_bias,
                generator=gen_a,
            )
            probs_a.append(out_a.emit_prob)
            if out_a.emitted_token is not None:
                events_a.append((f, out_a.emitted_token))
            forced_b = open_b.get(f, [])
            rp = sb.system_len + sb.frame_idx
            if prev_a:
                h_b = sb._feed([*prev_a, TICK_SENTINEL], [*([STREAM_PARTNER] * len(prev_a)), STREAM_TICK], rp)
            else:
                h_b = sb._feed([TICK_SENTINEL], STREAM_TICK, rp)
            p_b = 1.0 / (1.0 + math.exp(-float(model.emit_head(h_b.float().unsqueeze(0))[0].item())))
            probs_b.append(p_b)
            if forced_b:
                sb._feed([forced_b[0]], STREAM_SELF, rp)
                events_b.append((f, forced_b[0]))
            sb.frame_idx += 1
            prev_a = [out_a.emitted_token] if out_a.emitted_token is not None else []
            prev_b = [forced_b[0]] if forced_b else []
        else:
            out_a = sa.step(
                prev_b,
                temperature=temperature,
                top_p=top_p,
                emit_bias=emit_bias,
                generator=gen_a,
            )
            out_b = sb.step(
                prev_a,
                temperature=temperature,
                top_p=top_p,
                emit_bias=emit_bias,
                generator=gen_b,
            )
            probs_a.append(out_a.emit_prob)
            probs_b.append(out_b.emit_prob)
            if out_a.emitted_token is not None:
                events_a.append((f, out_a.emitted_token))
            if out_b.emitted_token is not None:
                events_b.append((f, out_b.emitted_token))
            prev_a = [out_a.emitted_token] if out_a.emitted_token is not None else []
            prev_b = [out_b.emitted_token] if out_b.emitted_token is not None else []

    return {
        "events_a": events_a,
        "events_b": events_b,
        "probs_a": probs_a,
        "probs_b": probs_b,
        "n_frames": n_frames,
        "opening_end_frame": open_end,
    }


def render_events(
    events_a: list[tuple[int, int]],
    events_b: list[tuple[int, int]],
    tokenizer: Any,
    label_a: str = "Agent",
    label_b: str = "Caller",
    gap_frames: int = 6,
) -> str:
    def _segs(events: list[tuple[int, int]], label: str) -> list[dict[str, Any]]:
        if not events:
            return []
        ev = sorted(events, key=lambda x: x[0])
        groups: list[list[tuple[int, int]]] = [[ev[0]]]
        for e in ev[1:]:
            if e[0] - groups[-1][-1][0] <= gap_frames:
                groups[-1].append(e)
            else:
                groups.append([e])
        out = []
        for g in groups:
            t0 = round(g[0][0] * FRAME_S, 2)
            t1 = round((g[-1][0] + 1) * FRAME_S, 2)
            txt = tokenizer.decode([tid for _, tid in g], skip_special_tokens=True).strip()
            if txt:
                out.append({"speaker": label, "start_s": t0, "end_s": t1, "text": txt})
        return out

    sa = _segs(events_a, label_a)
    sb = _segs(events_b, label_b)
    both = sorted(sa + sb, key=lambda x: (x["start_s"], x["end_s"], x["speaker"]))
    lines = []
    for seg in both:
        others = sb if seg["speaker"] == label_a else sa
        ov = any(o["start_s"] < seg["end_s"] and seg["start_s"] < o["end_s"] for o in others)
        tag = " [overlap]" if ov else ""
        lines.append(f"[{seg['start_s']:5.1f}s-{seg['end_s']:5.1f}s] {seg['speaker']}{tag}: {seg['text']}")
    return "\n".join(lines)
