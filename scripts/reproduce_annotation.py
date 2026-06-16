"""重新计算 scFoundation 官方细胞类型注释结果。

该脚本读取作者发布的预测结果，验证标签对齐，计算指标，并输出可用于报告的
结果文件。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scfoundation_repro.annotation import reproduce_dataset


DATA = ROOT / "data" / "official_annotation" / "data"
RESULTS = ROOT / "results" / "annotation"


def main() -> None:
    """在 Pancreas 和 PBMC 注释数据集上运行复现流程。"""

    # Pancreas 对应官方 notebook 中使用的 Segerstolpe 数据集。
    pancreas = reproduce_dataset(
        DATA / "seg-emb.pkl",
        DATA / "Segerstolpe-test-label.npy",
        DATA / "Segerstolpe-str_label.npy",
        RESULTS / "pancreas",
        "Pancreas",
    )
    # PBMC 对应 Zheng 68K 数据集，下方会检查四舍五入后的官方指标。
    pbmc = reproduce_dataset(
        DATA / "zheng-emb-2mlp.pkl",
        DATA / "zheng-test-label.npy",
        DATA / "zheng-str_label.npy",
        RESULTS / "pbmc",
        "PBMC",
    )
    if round(pbmc["accuracy"], 2) != 0.83 or round(pbmc["macro_f1"], 2) != 0.74:
        # 这个断言把复现结果锚定到作者 notebook 报告的数值。
        raise RuntimeError(f"PBMC metrics differ from the official notebook: {pbmc}")
    summary = {"pancreas": pancreas, "pbmc": pbmc}
    (RESULTS / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                name: {
                    # 逐类报告较长，控制台只打印紧凑版摘要。
                    key: value
                    for key, value in metrics.items()
                    if key != "per_class"
                }
                for name, metrics in summary.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
