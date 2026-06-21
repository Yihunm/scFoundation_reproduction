"""在自定义 PBMC 的 scFoundation embedding 上训练轻量细胞类型分类器。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scfoundation_repro.finetune import train_and_save_classifier  # noqa: E402


def main() -> None:
    """训练 LogisticRegression 或 MLPClassifier，并保存指标和可视化结果。"""

    parser = argparse.ArgumentParser()
    parser.add_argument("--classifier", default="logistic", choices=["logistic", "mlp"])
    parser.add_argument(
        "--dataset",
        type=Path,
        default=ROOT / "custom_dataset_work" / "processed" / "pbmc10k_custom.npz",
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=ROOT / "custom_dataset_work" / "embeddings",
    )
    parser.add_argument(
        "--models",
        type=Path,
        default=ROOT / "custom_dataset_work" / "models",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=ROOT / "custom_dataset_work" / "results",
    )
    args = parser.parse_args()

    metrics = train_and_save_classifier(
        dataset_path=args.dataset,
        embedding_dir=args.embeddings,
        model_dir=args.models,
        result_root=args.results,
        kind=args.classifier,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
