from __future__ import annotations

import json
from pathlib import Path

from scfoundation_repro.annotation import reproduce_dataset


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "official_annotation" / "data"
RESULTS = ROOT / "results" / "annotation"


def main() -> None:
    pancreas = reproduce_dataset(
        DATA / "seg-emb.pkl",
        DATA / "Segerstolpe-test-label.npy",
        DATA / "Segerstolpe-str_label.npy",
        RESULTS / "pancreas",
        "Pancreas",
    )
    pbmc = reproduce_dataset(
        DATA / "zheng-emb-2mlp.pkl",
        DATA / "zheng-test-label.npy",
        DATA / "zheng-str_label.npy",
        RESULTS / "pbmc",
        "PBMC",
    )
    if round(pbmc["accuracy"], 2) != 0.83 or round(pbmc["macro_f1"], 2) != 0.74:
        raise RuntimeError(f"PBMC metrics differ from the official notebook: {pbmc}")
    summary = {"pancreas": pancreas, "pbmc": pbmc}
    (RESULTS / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                name: {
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
