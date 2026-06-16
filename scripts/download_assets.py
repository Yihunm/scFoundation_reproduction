"""Prepare all official files needed by the reproduction.

This script expands the annotation artifacts shipped in the official GitHub
repository and downloads the Figshare raw data used for cell-type annotation.
The pretrained checkpoint is checked separately because the author hosts it on
SharePoint rather than Figshare.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scfoundation_repro.assets import Asset, download, safe_extract_zip


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Download/extract official assets into the project data directories."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-raw", action="store_true")
    args = parser.parse_args()

    # The official repository already includes annotation predictions as a ZIP.
    annotation_zip = ROOT / "official" / "annotation" / "annotation_data.zip"
    annotation_dir = ROOT / "data" / "official_annotation"
    safe_extract_zip(annotation_zip, annotation_dir)
    print(f"Extracted official annotation artifacts to {annotation_dir}")

    if not args.skip_raw:
        # Raw data come from Figshare and are verified by size and MD5.
        raw_root = ROOT / "data" / "raw"
        archive = download(Asset.cell_type_rawdata(), raw_root)
        safe_extract_zip(archive, raw_root / "cell_type_rawdata")
        print(f"Downloaded and extracted {archive.name}")

    model = Asset.model_checkpoint()
    model_target = ROOT / "weights" / model.filename
    if not model_target.exists():
        # SharePoint does not expose a stable anonymous direct link in urllib.
        print(
            "Model checkpoint requires the author's SharePoint download page:\n"
            f"  {model.url}\n"
            f"Save the {model.expected_size}-byte file as:\n  {model_target}"
        )


if __name__ == "__main__":
    main()
