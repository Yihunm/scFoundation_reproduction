"""Tests for CPU/CUDA device handling in the reproduction project."""

from scfoundation_repro.device import resolve_device
from pathlib import Path


def test_explicit_cpu_is_preserved():
    """A user-requested CPU run should not switch to CUDA."""

    assert resolve_device("cpu", cuda_available=True) == "cpu"


def test_auto_uses_cuda_only_when_available():
    """Automatic mode should use CUDA only when PyTorch reports it."""

    assert resolve_device("auto", cuda_available=True) == "cuda"
    assert resolve_device("auto", cuda_available=False) == "cpu"


def test_explicit_cuda_fails_when_unavailable():
    """Explicit CUDA requests should fail loudly on CPU-only machines."""

    try:
        resolve_device("cuda", cuda_available=False)
    except RuntimeError as exc:
        assert "cuda" in str(exc).lower()
    else:
        raise AssertionError("unavailable CUDA was accepted")


def test_official_inference_path_has_no_unconditional_cuda_calls():
    """Patched official files must remain runnable without a GPU."""

    root = Path(__file__).resolve().parents[1] / "official" / "model"
    for filename in ("load.py", "get_embedding.py"):
        source = (root / filename).read_text(encoding="utf-8")
        assert ".cuda()" not in source
