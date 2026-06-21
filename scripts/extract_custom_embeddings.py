"""冻结 scFoundation，为自定义 PBMC 训练集和测试集提取细胞 embedding。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scfoundation_repro.embedding import extract_and_save_embeddings  # noqa: E402


def main() -> None:
    """读取标准 npz 数据集，生成 train/test 的 3072 维 embedding 文件。"""

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "custom_dataset_work" / "processed" / "pbmc10k_custom.npz",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "custom_dataset_work" / "embeddings",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "weights" / "models.ckpt",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--max-train",
        type=int,
        default=None,
        help="仅提取前 N 个训练细胞，便于 CPU 上先跑通真实数据微调流程。",
    )
    parser.add_argument(
        "--max-test",
        type=int,
        default=None,
        help="仅提取前 N 个测试细胞，便于 CPU 上先跑通真实数据微调流程。",
    )
    args = parser.parse_args()

    summary = extract_and_save_embeddings(
        dataset_path=args.input,
        output_dir=args.output,
        checkpoint_path=args.checkpoint,
        project_root=ROOT,
        device=args.device,
        batch_size=args.batch_size,
        max_train=args.max_train,
        max_test=args.max_test,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
