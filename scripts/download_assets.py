"""准备复现所需的全部官方文件。

这个脚本会解压官方 GitHub 仓库中的注释实验结果，并下载 Figshare 上的
细胞类型注释原始数据。预训练权重单独处理，因为作者把它放在 SharePoint，
而不是 Figshare。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scfoundation_repro.assets import Asset, download, safe_extract_zip


def main() -> None:
    """把官方资源下载或解压到本项目的数据目录中。"""

    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-raw", action="store_true")
    args = parser.parse_args()

    # 官方仓库已经把注释预测结果打包成 ZIP。
    annotation_zip = ROOT / "official" / "annotation" / "annotation_data.zip"
    annotation_dir = ROOT / "data" / "official_annotation"
    safe_extract_zip(annotation_zip, annotation_dir)
    print(f"Extracted official annotation artifacts to {annotation_dir}")

    if not args.skip_raw:
        # 原始数据来自 Figshare，下载后按文件大小和 MD5 校验。
        raw_root = ROOT / "data" / "raw"
        archive = download(Asset.cell_type_rawdata(), raw_root)
        safe_extract_zip(archive, raw_root / "cell_type_rawdata")
        print(f"Downloaded and extracted {archive.name}")

    model = Asset.model_checkpoint()
    model_target = ROOT / "weights" / model.filename
    if not model_target.exists():
        # SharePoint 没有稳定的 urllib 匿名直链，因此给出人工保存路径。
        print(
            "Model checkpoint requires the author's SharePoint download page:\n"
            f"  {model.url}\n"
            f"Save the {model.expected_size}-byte file as:\n  {model_target}"
        )


if __name__ == "__main__":
    main()
