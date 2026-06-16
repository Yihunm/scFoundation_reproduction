"""汇总官方原始注释数据集。

该脚本为 Figshare 原始文件生成紧凑的 JSON 摘要，便于报告中说明数据规模、
特征维度和类别名称。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scfoundation_repro.raw_data import summarize_h5ad, summarize_npy_dataset


def main() -> None:
    """发现原始数据集，并把摘要写入 results/raw_data。"""

    gene_file = ROOT / "official" / "OS_scRNA_gene_index.19264.tsv"
    # 官方基因列表定义了 19,264 维基因特征空间。
    expected_genes = {
        line.split("\t")[0].strip()
        for line in gene_file.read_text(encoding="utf-8").splitlines()[1:]
        if line.strip()
    }
    raw_root = ROOT / "data" / "raw" / "cell_type_rawdata"
    h5ad_files = sorted(raw_root.rglob("*.h5ad"))
    # 下载到的细胞类型原始数据使用按划分存放的 NumPy 目录。
    npy_directories = sorted(
        {
            path.parent
            for path in raw_root.rglob("*.npy")
            if "count" in path.stem.lower()
        }
    )
    if not h5ad_files and not npy_directories:
        raise FileNotFoundError(f"No supported datasets found under {raw_root}")
    output = ROOT / "results" / "raw_data"
    output.mkdir(parents=True, exist_ok=True)
    summaries = [
        # 保留 h5ad 支持，后续接入自定义数据集时可复用。
        summarize_h5ad(path, expected_genes) for path in h5ad_files
    ] + [summarize_npy_dataset(path) for path in npy_directories]
    (output / "summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
