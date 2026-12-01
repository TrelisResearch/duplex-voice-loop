"""Convert Duplex-Text-1 BF16 weights into a compact 4-bit MLX checkpoint.

Produces a standalone `mlx-4bit/` folder (or uploadable subfolder for `Trelis/Duplex-text-1`)
containing:
- Quantized 4-bit MLX backbone weights (`model.safetensors`, group_size=64, skipping small
  DeltaNet scalar gates `in_proj_a`/`in_proj_b`)
- Updated `config.json` with `quantization` metadata
- Unchanged FP32 `duplex_heads.safetensors` and `duplex_config.json` (plus tokenizer files
  for standalone local usage).

Usage:
    uv run convert_mlx_4bit.py --src Trelis/Duplex-text-1 --out ./mlx_models/Duplex-text-1-mlx-4bit
    uv run convert_mlx_4bit.py --src Trelis/Duplex-text-1 --out ./mlx-4bit --bits 4 --group-size 64
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs

from duplex_mlx import build_mlx_quant_predicate


def convert_to_mlx_quantized(
    src_repo_or_dir: str,
    out_dir: Path,
    *,
    bits: int = 4,
    group_size: int = 64,
    quantize_embeddings: bool = True,
    include_tokenizer: bool = True,
    token: str | None = None,
) -> dict[str, Any]:
    """Convert BF16 Duplex-Text-1 into an MLX quantized checkpoint directory."""
    t0 = time.perf_counter()
    p = Path(src_repo_or_dir)
    if p.exists():
        src_dir = p
    else:
        from huggingface_hub import snapshot_download

        allow = [
            "config.json",
            "generation_config.json",
            "duplex_config.json",
            "duplex_heads.safetensors",
            "model*.safetensors",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        ]
        src_dir = Path(snapshot_download(src_repo_or_dir, allow_patterns=allow, token=token))

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config", cfg)
    args = TextModelArgs.from_dict(text_cfg)
    backbone = TextModel(args)

    weight_files = sorted(w for w in src_dir.glob("model*.safetensors"))
    if not weight_files:
        raise FileNotFoundError(f"No model*.safetensors found in {src_dir}")

    print(f"[convert_mlx] Loading BF16 weights from {src_dir} ({len(weight_files)} file(s))...", flush=True)
    raw: dict[str, mx.array] = {}
    for wf in weight_files:
        raw.update(mx.load(str(wf)))

    sanitized = backbone.sanitize(raw)
    backbone.load_weights(list(sanitized.items()), strict=True)
    del raw, sanitized

    print(
        f"[convert_mlx] Quantizing to {bits}-bit MLX (group_size={group_size}, quantize_embeddings={quantize_embeddings})...",
        flush=True,
    )
    nn.quantize(
        backbone,
        group_size=group_size,
        bits=bits,
        class_predicate=build_mlx_quant_predicate(quantize_embeddings=quantize_embeddings),
    )
    mx.eval(backbone.parameters())

    out_dir.mkdir(parents=True, exist_ok=True)
    flat_weights = dict(tree_flatten(backbone.parameters()))
    out_weights = out_dir / "model.safetensors"
    mx.save_safetensors(str(out_weights), flat_weights, metadata={"format": "mlx"})

    out_cfg = dict(cfg)
    out_cfg["quantization"] = {
        "group_size": group_size,
        "bits": bits,
        "quantize_embeddings": quantize_embeddings,
    }
    (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    for fname in ("generation_config.json", "duplex_config.json", "duplex_heads.safetensors"):
        fp = src_dir / fname
        if fp.exists():
            shutil.copy2(fp, out_dir / fname)
    if include_tokenizer:
        for fname in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            fp = src_dir / fname
            if fp.exists():
                shutil.copy2(fp, out_dir / fname)

    size_gb = round(out_weights.stat().st_size / (1024**3), 3)
    elapsed_s = round(time.perf_counter() - t0, 2)
    summary = {
        "src": src_repo_or_dir,
        "out_dir": str(out_dir),
        "bits": bits,
        "group_size": group_size,
        "quantize_embeddings": quantize_embeddings,
        "weights_gb": size_gb,
        "n_tensors": len(flat_weights),
        "elapsed_s": elapsed_s,
    }
    print(f"[convert_mlx] Done: {json.dumps(summary)}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="Trelis/Duplex-text-1", help="HF repo ID or local BF16 checkpoint directory")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for quantized MLX weights")
    ap.add_argument("--bits", type=int, default=4, choices=(4, 6, 8))
    ap.add_argument("--group-size", type=int, default=64, choices=(32, 64, 128))
    ap.add_argument("--keep-fp-embeddings", action="store_true", help="Keep tied embed_tokens/lm_head unquantized")
    ap.add_argument("--no-tokenizer", action="store_true", help="Omit tokenizer files (for subfolder export)")
    args = ap.parse_args()

    convert_to_mlx_quantized(
        args.src,
        args.out,
        bits=args.bits,
        group_size=args.group_size,
        quantize_embeddings=not args.keep_fp_embeddings,
        include_tokenizer=not args.no_tokenizer,
        token=os.environ.get("HF_TOKEN"),
    )


if __name__ == "__main__":
    main()
