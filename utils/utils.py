import numpy as np
import torch


def next_power_of_2(x):
    return 1 if x == 0 else 2 ** (x - 1).bit_length()


def resolve_device(device):
    """
    Resolve a device string to a concrete one.

    "auto" (or None) selects CUDA when available and falls back to CPU,
    so the pipeline runs on machines without a GPU. Explicit values such as
    "cuda", "cpu" or "mps" are returned unchanged.
    """
    if device is None or device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def resolve_dtype(torch_dtype, device):
    """
    Resolve a torch dtype (name or torch.dtype) for the given device.

    float16 is downgraded to float32 on CPU, where half precision is largely
    unsupported and would crash or run extremely slowly.
    """
    dtype = torch_dtype if isinstance(torch_dtype, torch.dtype) else getattr(torch, torch_dtype)
    if device == "cpu" and dtype == torch.float16:
        dtype = torch.float32
    return dtype


def int2float(sound):
    """
    Taken from https://github.com/snakers4/silero-vad
    """

    abs_max = np.abs(sound).max()
    sound = sound.astype("float32")
    if abs_max > 0:
        sound *= 1 / 32768
    sound = sound.squeeze()  # depends on the use case
    return sound
