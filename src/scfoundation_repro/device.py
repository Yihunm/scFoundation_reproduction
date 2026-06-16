"""Device selection helper for CPU/CUDA-compatible reproduction scripts."""

from __future__ import annotations


def resolve_device(requested: str, cuda_available: bool) -> str:
    """Resolve an explicit or automatic device request."""

    normalized = requested.lower()
    if normalized == "auto":
        return "cuda" if cuda_available else "cpu"
    if normalized == "cuda" and not cuda_available:
        raise RuntimeError("CUDA was requested but is not available")
    if normalized not in {"cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    return normalized
