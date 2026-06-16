"""Recompute official scFoundation cell-type annotation results.

The script reads the author's published prediction artifacts, verifies label
alignment, calculates metrics, and writes report-ready result files.
"""

from __future__ import annotations

import json
from pathlib import Path

from scfoundation_repro.annotation import reproduce_dataset


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "official_annotation" / "data"
RESULTS = ROOT / "results" / "annotation"


def main() -> None:
    """Run the reproduction for Pancreas and PBMC annotation datasets."""

    # Pancreas is the Segerstolpe dataset used by the official notebook.
    pancreas = reproduce_dataset(
        DATA / "seg-emb.pkl",
        DATA / "Segerstolpe-test-label.npy",
        DATA / "Segerstolpe-str_label.npy",
        RESULTS / "pancreas",
        "Pancreas",
    )
    # PBMC is the Zheng 68K dataset; its rounded metrics are checked below.
    pbmc = reproduce_dataset(
        DATA / "zheng-emb-2mlp.pkl",
        DATA / "zheng-test-label.npy",
        DATA / "zheng-str_label.npy",
        RESULTS / "pbmc",
        "PBMC",
    )
    if round(pbmc["accuracy"], 2) != 0.83 or round(pbmc["macro_f1"], 2) != 0.74:
        # This assertion anchors the reproduction to the author's notebook.
        raise RuntimeError(f"PBMC metrics differ from the official notebook: {pbmc}")
    summary = {"pancreas": pancreas, "pbmc": pbmc}
    (RESULTS / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                name: {
                    # The per-class report is large, so console output stays compact.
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
