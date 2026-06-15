from __future__ import annotations


def resolve_device(requested: str, cuda_available: bool) -> str:
    normalized = requested.lower()
    if normalized == "auto":
        return "cuda" if cuda_available else "cpu"
    if normalized == "cuda" and not cuda_available:
        raise RuntimeError("CUDA was requested but is not available")
    if normalized not in {"cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    return normalized
