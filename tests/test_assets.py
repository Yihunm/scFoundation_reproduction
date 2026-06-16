"""Tests for downloading, checksums, and safe archive extraction."""

import hashlib
from pathlib import Path

from scfoundation_repro.assets import Asset, md5sum, safe_extract_zip


def test_asset_manifest_has_official_annotation_raw_data():
    """The Figshare raw-data manifest must remain pinned to official metadata."""

    asset = Asset.cell_type_rawdata()
    assert asset.filename == "cell_type_rawdata.zip"
    assert asset.expected_size == 131_774_134
    assert asset.md5 == "b1458d7d08a88481751741826eecc4f5"
    assert asset.url == "https://ndownloader.figshare.com/files/44477936"


def test_md5sum_reads_file_in_binary_chunks(tmp_path: Path):
    """Checksum calculation should work on binary files."""

    path = tmp_path / "sample.bin"
    path.write_bytes(b"scFoundation")
    assert md5sum(path) == hashlib.md5(b"scFoundation").hexdigest()


def test_safe_extract_zip_rejects_parent_traversal(tmp_path: Path):
    """Malicious ZIP members must not escape the extraction directory."""

    import zipfile

    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../escape.txt", "bad")

    try:
        safe_extract_zip(archive, tmp_path / "out")
    except ValueError as exc:
        assert "unsafe" in str(exc).lower()
    else:
        raise AssertionError("unsafe archive was accepted")
