"""把真实 PBMC h5ad 数据整理为轻量分类器微调使用的标准 npz。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scfoundation_repro.custom_dataset import (  # noqa: E402
    PBMC_FILENAME,
    PBMC_LABEL_COLUMN,
    prepare_custom_pbmc_dataset,
)


def main() -> None:
    """读取真实 PBMC 数据，完成标签编码、分层划分和基因对齐。"""

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "custom_dataset_work" / "raw" / PBMC_FILENAME,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "custom_dataset_work" / "processed" / "pbmc10k_custom.npz",
    )
    parser.add_argument(
        "--gene-index",
        type=Path,
        default=ROOT / "official" / "OS_scRNA_gene_index.19264.tsv",
    )
    parser.add_argument("--label-column", default=PBMC_LABEL_COLUMN)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    summary = prepare_custom_pbmc_dataset(
        input_path=args.input,
        output_path=args.output,
        gene_index_path=args.gene_index,
        label_column=args.label_column,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
