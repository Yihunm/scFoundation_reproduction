from scfoundation_repro.device import resolve_device
from pathlib import Path


def test_explicit_cpu_is_preserved():
    assert resolve_device("cpu", cuda_available=True) == "cpu"


def test_auto_uses_cuda_only_when_available():
    assert resolve_device("auto", cuda_available=True) == "cuda"
    assert resolve_device("auto", cuda_available=False) == "cpu"


def test_explicit_cuda_fails_when_unavailable():
    try:
        resolve_device("cuda", cuda_available=False)
    except RuntimeError as exc:
        assert "cuda" in str(exc).lower()
    else:
        raise AssertionError("unavailable CUDA was accepted")


def test_official_inference_path_has_no_unconditional_cuda_calls():
    root = Path(__file__).resolve().parents[1] / "official" / "model"
    for filename in ("load.py", "get_embedding.py"):
        source = (root / filename).read_text(encoding="utf-8")
        assert ".cuda()" not in source
