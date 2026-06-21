"""下载真实 PBMC h5ad 数据到独立 custom_dataset_work 工作区。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scfoundation_repro.custom_dataset import (  # noqa: E402
    PBMC_FILENAME,
    PBMC_URL,
    download_file,
    write_source_metadata,
)


def main() -> None:
    """下载公开真实 PBMC 数据，并写出 source.json 数据来源说明。"""

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "custom_dataset_work" / "raw" / PBMC_FILENAME,
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    target = download_file(PBMC_URL, args.output, force=args.force)
    metadata = write_source_metadata(target.parent / "source.json")
    print(json.dumps({"data_path": str(target), "source": metadata}, indent=2))


if __name__ == "__main__":
    main()
