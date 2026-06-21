"""测试项目依赖配置是否能让本地包被安装和识别。"""

from pathlib import Path


def test_requirements_installs_local_package_with_all_extras():
    """requirements.txt 应该安装本地包和复现所需依赖。"""

    root = Path(__file__).resolve().parents[1]
    requirements = (root / "requirements.txt").read_text(encoding="utf-8")
    assert "-e ." in requirements
    assert "joblib>=1.4" in requirements
    assert "numpy>=1.26,<3" in requirements
    assert "torch>=2.2" in requirements
    assert "pytest>=8" in requirements
