"""下载、校验并安全解压 scFoundation 官方资源。

这个模块集中保存复现脚本用到的下载地址、预期文件大小和校验值，
让数据来源写在代码里，而不是散落在一次性的命令中。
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
    """描述一个可复现下载文件所需的元信息。"""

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
    """分块计算文件 MD5，避免一次性读入大文件。"""

    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_asset(path: Path, asset: Asset) -> None:
    """在文件不完整或校验失败时立即报错。"""

    if path.stat().st_size != asset.expected_size:
        raise ValueError(
            f"{path.name} has {path.stat().st_size} bytes; "
            f"expected {asset.expected_size}"
        )
    if asset.md5 and md5sum(path) != asset.md5:
        raise ValueError(f"{path.name} failed MD5 verification")


def download(asset: Asset, destination: Path) -> Path:
    """下载一个资源，并在通过校验后才认为它可用。"""

    destination.mkdir(parents=True, exist_ok=True)
    target = destination / asset.filename
    if target.exists():
        # 已存在的文件也必须走同一套校验流程，不能直接信任。
        verify_asset(target, asset)
        return target

    # 先写入临时后缀，这样中断下载不会伪装成完整文件。
    partial = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(
        asset.url, headers={"User-Agent": "scFoundation-reproduction/0.1"}
    )
    with urllib.request.urlopen(request) as response, partial.open("wb") as output:
        # 原始数据和模型权重都较大，因此采用流式复制。
        shutil.copyfileobj(response, output, length=1024 * 1024)
    partial.replace(target)
    verify_asset(target, asset)
    return target


def safe_extract_zip(archive: Path, destination: Path) -> None:
    """解压 ZIP 文件，同时阻止路径穿越条目写到目标目录之外。"""

    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            target = (destination / member.filename).resolve()
            if root != target and root not in target.parents:
                # 防止恶意压缩包把文件写到指定目录之外。
                raise ValueError(f"Unsafe ZIP member: {member.filename}")
        handle.extractall(destination)
