"""检查官方原始注释数据集。

Figshare 上的注释数据主要以 NumPy count 矩阵发布，而不是单个 AnnData 文件。
这个模块同时支持两种格式，方便报告中说明细胞数、基因维度、标签和
训练/验证/测试划分。
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import anndata as ad
import numpy as np


LABEL_CANDIDATES = (
    "cell_type",
    "celltype",
    "cell_type_label",
    "true_label",
    "true_strlabels",
    "label",
)


def _find_label_column(columns: list[str]) -> str | None:
    """在常见 AnnData 命名中寻找可能的细胞类型标签列。"""

    lower_to_original = {column.lower(): column for column in columns}
    for candidate in LABEL_CANDIDATES:
        if candidate in lower_to_original:
            return lower_to_original[candidate]
    for column in columns:
        lowered = column.lower()
        if "cell" in lowered and "type" in lowered:
            return column
    return None


def summarize_h5ad(path: Path, expected_genes: set[str] | None = None) -> dict:
    """在不完整读入表达矩阵的情况下汇总 AnnData 文件。"""

    data = ad.read_h5ad(path, backed="r")
    try:
        label_column = _find_label_column(list(data.obs.columns))
        label_counts = {}
        if label_column:
            # 标签统一转为字符串，保证 JSON 输出稳定。
            counts = Counter(str(value) for value in data.obs[label_column].tolist())
            label_counts = dict(counts.most_common())
        genes = {str(name) for name in data.var_names}
        summary = {
            "path": str(path),
            "n_cells": int(data.n_obs),
            "n_genes": int(data.n_vars),
            "label_column": label_column,
            "label_counts": label_counts,
        }
        if expected_genes is not None:
            summary["expected_gene_overlap"] = len(genes & expected_genes)
            summary["expected_gene_count"] = len(expected_genes)
        return summary
    finally:
        data.file.close()


def _find_partition_file(directory: Path, split: str, kind: str) -> Path:
    """定位某个 train/valid/test 划分对应的 count 或 label 文件。"""

    normalized_split = split.lower()
    candidates = []
    for path in directory.glob("*.npy"):
        normalized = path.stem.lower().replace("_", "-")
        if normalized_split in normalized and kind in normalized:
            candidates.append(path)
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one {split} {kind} file in {directory}, found {candidates}"
        )
    return candidates[0]


def summarize_npy_dataset(directory: Path) -> dict:
    """汇总一个按划分存放的官方 NumPy 数据集目录。"""

    partitions = {}
    n_genes = None
    for split in ("train", "valid", "test"):
        count_path = _find_partition_file(directory, split, "count")
        label_path = _find_partition_file(directory, split, "label")
        # PBMC 训练集较大，使用内存映射避免一次性载入。
        counts = np.load(count_path, mmap_mode="r")
        labels = np.load(label_path, mmap_mode="r")
        if counts.ndim != 2 or labels.ndim != 1:
            raise ValueError(f"Unexpected array rank in {directory} {split}")
        if counts.shape[0] != labels.shape[0]:
            raise ValueError(f"Cell and label counts differ in {directory} {split}")
        if n_genes is None:
            n_genes = int(counts.shape[1])
        elif counts.shape[1] != n_genes:
            # 所有划分必须共享同一个 19,264 基因特征空间。
            raise ValueError(f"Gene dimensions differ between splits in {directory}")
        partitions[split] = {
            "n_cells": int(counts.shape[0]),
            "count_file": str(count_path),
            "label_file": str(label_path),
        }

    class_files = [
        path
        for path in directory.glob("*.npy")
        if "str-label" in path.stem.lower().replace("_", "-")
    ]
    if len(class_files) != 1:
        raise ValueError(f"Expected one class-name file in {directory}")
    # 类别名用于把整数标签映射回具体的生物学细胞类型。
    class_names = np.load(class_files[0], allow_pickle=True)
    return {
        "path": str(directory),
        "n_genes": n_genes,
        "partitions": partitions,
        "total_cells": sum(item["n_cells"] for item in partitions.values()),
        "class_names": [str(value) for value in class_names],
    }
