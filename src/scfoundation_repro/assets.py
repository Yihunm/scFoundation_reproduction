"""Download, verify, and safely unpack official scFoundation assets.

This module centralizes the URLs, expected sizes, and checksums used by the
reproduction scripts so that data provenance is visible in code, not hidden in
one-off shell commands.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Asset:
    """Metadata needed to acquire one reproducible external file."""

    filename: str
    url: str
    expected_size: int
    md5: str | None = None

    @classmethod
    def cell_type_rawdata(cls) -> "Asset":
        return cls(
            filename="cell_type_rawdata.zip",
            url="https://ndownloader.figshare.com/files/44477936",
            expected_size=131_774_134,
            md5="b1458d7d08a88481751741826eecc4f5",
        )

    @classmethod
    def model_checkpoint(cls) -> "Asset":
        return cls(
            filename="models.ckpt",
            url=(
                "https://hopebio2020.sharepoint.com/:f:/s/PublicSharedfiles/"
                "IgBlEJ72TBE5Q76AmgXbgjXiAR69fzcrgzqgUYdSThPLrqk"
            ),
            expected_size=1_432_587_886,
        )


def md5sum(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute a file MD5 without loading large archives into memory."""

    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_asset(path: Path, asset: Asset) -> None:
    """Fail fast when a downloaded file is incomplete or corrupted."""

    if path.stat().st_size != asset.expected_size:
        raise ValueError(
            f"{path.name} has {path.stat().st_size} bytes; "
            f"expected {asset.expected_size}"
        )
    if asset.md5 and md5sum(path) != asset.md5:
        raise ValueError(f"{path.name} failed MD5 verification")


def download(asset: Asset, destination: Path) -> Path:
    """Download one asset and verify it before exposing it as complete."""

    destination.mkdir(parents=True, exist_ok=True)
    target = destination / asset.filename
    if target.exists():
        # Existing files are trusted only after the same verification path.
        verify_asset(target, asset)
        return target

    # Write to a temporary suffix first so interrupted downloads are obvious.
    partial = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(
        asset.url, headers={"User-Agent": "scFoundation-reproduction/0.1"}
    )
    with urllib.request.urlopen(request) as response, partial.open("wb") as output:
        # Stream in chunks; the raw data and model checkpoint are large.
        shutil.copyfileobj(response, output, length=1024 * 1024)
    partial.replace(target)
    verify_asset(target, asset)
    return target


def safe_extract_zip(archive: Path, destination: Path) -> None:
    """Extract a ZIP archive while blocking path traversal entries."""

    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            target = (destination / member.filename).resolve()
            if root != target and root not in target.parents:
                # Prevent archives from writing outside the requested folder.
                raise ValueError(f"Unsafe ZIP member: {member.filename}")
        handle.extractall(destination)
