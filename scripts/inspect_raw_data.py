"""Summarize the official raw annotation datasets.

This produces a compact JSON description of the raw Figshare files so the
report can document dataset sizes, feature dimensions, and class names.
"""

from __future__ import annotations

import json
from pathlib import Path

from scfoundation_repro.raw_data import summarize_h5ad, summarize_npy_dataset


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Discover raw datasets and write their summaries to results/raw_data."""

    gene_file = ROOT / "official" / "OS_scRNA_gene_index.19264.tsv"
    # The official gene list defines the 19,264-gene feature space.
    expected_genes = {
        line.split("\t")[0].strip()
        for line in gene_file.read_text(encoding="utf-8").splitlines()[1:]
        if line.strip()
    }
    raw_root = ROOT / "data" / "raw" / "cell_type_rawdata"
    h5ad_files = sorted(raw_root.rglob("*.h5ad"))
    # The downloaded cell-type raw data use NumPy split directories.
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
        # h5ad support is kept for future custom datasets.
        summarize_h5ad(path, expected_genes) for path in h5ad_files
    ] + [summarize_npy_dataset(path) for path in npy_directories]
    (output / "summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
