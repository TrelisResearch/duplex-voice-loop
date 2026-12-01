"""PyTorch MPS (and CPU/CUDA) backend loader for Duplex-Text-1 on Apple Silicon."""

from __future__ import annotations

import os

# Enable seamless CPU fallback for any rare Metal op gap before importing torch.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch

from duplex_inference import RECOMMENDED_SPOKEN_SAMPLING, DuplexStreamer, DuplexText1


def pick_torch_device(requested: str = "auto") -> str:
    """Resolve 'auto' -> 'mps' on Apple Silicon, 'cuda' on NVIDIA, else 'cpu'."""
    req = requested.strip().lower()
    if req != "auto":
        return req
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_mps_duplex_model(
    repo_or_dir: str = "Trelis/Duplex-text-1",
    *,
    device: str = "auto",
    dtype_name: str = "bfloat16",
    token: str | None = None,
    warmup: bool = True,
) -> tuple[DuplexText1, str]:
    """Load Duplex-Text-1 BF16 weights on Apple Silicon PyTorch MPS (or CPU/CUDA).

    Args:
        repo_or_dir: Hugging Face repo ID or local directory containing BF16 weights.
        device: 'auto', 'mps', 'cuda', or 'cpu'.
        dtype_name: 'bfloat16', 'float16', or 'float32'.
        token: Optional Hugging Face token for private repos.
        warmup: Run two short ticks after load to compile Metal/MPS shaders before live audio.
    """
    dev = pick_torch_device(device)
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if dtype_name.lower() not in dtype_map:
        raise ValueError(f"Unsupported dtype {dtype_name!r}; expected bfloat16, float16, or float32")
    dtype = dtype_map[dtype_name.lower()]
    if dev == "cpu" and dtype == torch.float16:
        dtype = torch.bfloat16

    model = DuplexText1.from_pretrained(
        repo_or_dir,
        variant="bf16",
        dtype=dtype,
        device=dev,
        use_kernels=(dev.startswith("cuda")),
        token=token,
    )
    if warmup:
        st = model.new_streamer("You are a helpful assistant.", device=dev)
        st.step([], force_emit=False, temperature=0.0)
        st.step([], force_emit=True, temperature=0.0)
        if dev == "mps" and hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
    return model, dev


__all__ = [
    "DuplexStreamer",
    "DuplexText1",
    "RECOMMENDED_SPOKEN_SAMPLING",
    "load_mps_duplex_model",
    "pick_torch_device",
]
