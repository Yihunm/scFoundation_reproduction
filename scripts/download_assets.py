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

    # 把official" / "annotation" / "annotation_data.zip这个官方仓库里的注释实验结果解压到当前目录下的data/official_annotation
    annotation_zip = ROOT / "official" / "annotation" / "annotation_data.zip"
    annotation_dir = ROOT / "data" / "official_annotation"
    safe_extract_zip(annotation_zip, annotation_dir)
    print(f"提取官方标注工件至 {annotation_dir}")

    """下载 Figshare 上的细胞类型注释原始数据"""
    if not args.skip_raw:
        # 原始数据来自 Figshare，下载后按文件大小和 MD5 校验。
        raw_root = ROOT / "data" / "raw"
        archive = download(Asset.cell_type_rawdata(), raw_root)
        safe_extract_zip(archive, raw_root / "cell_type_rawdata")
        print(f"下载并解压 {archive.name}")

    model = Asset.model_checkpoint()
    model_target = ROOT / "weights" / model.filename
    if not model_target.exists():
        # SharePoint 没有稳定的 urllib 匿名直链，因此给出人工保存路径。
        print(
            "需要从作者的SharePoint下载页面下载模型权重:\n"
            f"  {model.url}\n"
            f"保存 {model.expected_size}-字节文件到:\n  {model_target}"
        )


if __name__ == "__main__":
    main()
