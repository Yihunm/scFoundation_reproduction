"""Inspect official raw annotation datasets.

The Figshare annotation data are released as NumPy count matrices rather than a
single AnnData file. This module summarizes both formats so the report can state
cell counts, gene dimensions, labels, and train/valid/test splits.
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
    """Find a likely cell-type label column across common AnnData conventions."""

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
    """Summarize one AnnData file without loading the full matrix into memory."""

    data = ad.read_h5ad(path, backed="r")
    try:
        label_column = _find_label_column(list(data.obs.columns))
        label_counts = {}
        if label_column:
            # Labels are converted to strings so JSON output is stable.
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
    """Locate a count or label file for a named train/valid/test split."""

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
    """Summarize an official NumPy dataset directory split by partition."""

    partitions = {}
    n_genes = None
    for split in ("train", "valid", "test"):
        count_path = _find_partition_file(directory, split, "count")
        label_path = _find_partition_file(directory, split, "label")
        # Memory-map the arrays because PBMC train counts are large.
        counts = np.load(count_path, mmap_mode="r")
        labels = np.load(label_path, mmap_mode="r")
        if counts.ndim != 2 or labels.ndim != 1:
            raise ValueError(f"Unexpected array rank in {directory} {split}")
        if counts.shape[0] != labels.shape[0]:
            raise ValueError(f"Cell and label counts differ in {directory} {split}")
        if n_genes is None:
            n_genes = int(counts.shape[1])
        elif counts.shape[1] != n_genes:
            # All splits must share the same aligned 19,264-gene feature space.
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
    # Class names map integer labels back to biological cell-type names.
    class_names = np.load(class_files[0], allow_pickle=True)
    return {
        "path": str(directory),
        "n_genes": n_genes,
        "partitions": partitions,
        "total_cells": sum(item["n_cells"] for item in partitions.values()),
        "class_names": [str(value) for value in class_names],
    }
