from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from scfoundation_repro.assets import Asset, download, safe_extract_zip


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-raw", action="store_true")
    args = parser.parse_args()

    annotation_zip = ROOT / "official" / "annotation" / "annotation_data.zip"
    annotation_dir = ROOT / "data" / "official_annotation"
    safe_extract_zip(annotation_zip, annotation_dir)
    print(f"Extracted official annotation artifacts to {annotation_dir}")

    if not args.skip_raw:
        raw_root = ROOT / "data" / "raw"
        archive = download(Asset.cell_type_rawdata(), raw_root)
        safe_extract_zip(archive, raw_root / "cell_type_rawdata")
        print(f"Downloaded and extracted {archive.name}")

    model = Asset.model_checkpoint()
    model_target = ROOT / "weights" / model.filename
    if not model_target.exists():
        print(
            "Model checkpoint requires the author's SharePoint download page:\n"
            f"  {model.url}\n"
            f"Save the {model.expected_size}-byte file as:\n  {model_target}"
        )


if __name__ == "__main__":
    main()
