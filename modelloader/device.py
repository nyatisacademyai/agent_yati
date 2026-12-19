"""Choose the device and dtype for Transformers inference."""

import sys
import warnings


def transformers_device(path):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    device_name = "CPU"
    if device == "cuda":
        backend = "ROCm" if torch.version.hip else "CUDA"
        device_name = f"{torch.cuda.get_device_name()} ({backend})"
        if torch.version.hip:
            warnings.filterwarnings(
                "ignore",
                message=r"^Using AOTriton backend for Efficient Attention forward\.\.\.",
                category=UserWarning,
                module=r"^transformers\.integrations\.sdpa_attention$",
            )
    print(f"Loading Transformers model from {path} on {device_name}...", file=sys.stderr)
    return device, dtype
