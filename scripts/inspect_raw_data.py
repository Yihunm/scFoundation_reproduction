from __future__ import annotations

import json
from pathlib import Path

from scfoundation_repro.raw_data import summarize_h5ad, summarize_npy_dataset


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    gene_file = ROOT / "official" / "OS_scRNA_gene_index.19264.tsv"
    expected_genes = {
        line.split("\t")[0].strip()
        for line in gene_file.read_text(encoding="utf-8").splitlines()[1:]
        if line.strip()
    }
    raw_root = ROOT / "data" / "raw" / "cell_type_rawdata"
    h5ad_files = sorted(raw_root.rglob("*.h5ad"))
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
        summarize_h5ad(path, expected_genes) for path in h5ad_files
    ] + [summarize_npy_dataset(path) for path in npy_directories]
    (output / "summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
