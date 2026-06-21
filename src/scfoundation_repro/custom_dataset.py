"""真实 PBMC 自定义数据集的下载元信息、读取、基因对齐和标准格式保存。"""

from __future__ import annotations

import json
import shutil
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
from sklearn.model_selection import train_test_split


PBMC_DATASET_NAME = "10k Human PBMCs from a Healthy Donor"
PBMC_FILENAME = "adPBMC_ref_040623.h5ad"
PBMC_URL = (
    "https://cnobjects.s3.amazonaws.com/singleCellNet/pySCN/resources/"
    "notebook_data/adPBMC_ref_040623.h5ad"
)
PBMC_SOURCE_PAGE = (
    "https://cahanlab-pysinglecellnet.readthedocs-hosted.com/stable/"
    "notebooks/quickstart.html"
)
PBMC_LABEL_COLUMN = "cell_type"


def write_source_metadata(path: Path, downloaded_at: str | None = None) -> dict[str, Any]:
    """写出真实 PBMC 数据来源说明，便于报告中交代数据出处。"""

    metadata = {
        "dataset_name": PBMC_DATASET_NAME,
        "filename": PBMC_FILENAME,
        "url": PBMC_URL,
        "source_page": PBMC_SOURCE_PAGE,
        "label_column": PBMC_LABEL_COLUMN,
        "downloaded_at": downloaded_at or date.today().isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return metadata


def download_file(url: str, target: Path, force: bool = False) -> Path:
    """把远程真实数据下载到独立工作区，并使用 .part 文件避免半成品混入流程。"""

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not force:
        return target
    partial = target.with_suffix(target.suffix + ".part")
    request = urllib.request.Request(
        url, headers={"User-Agent": "scFoundation-reproduction/0.1"}
    )
    with urllib.request.urlopen(request) as response, partial.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
    partial.replace(target)
    return target


def read_target_genes(path: Path) -> list[str]:
    """读取官方 19,264 基因索引文件第一列，作为 scFoundation 输入基因顺序。"""

    genes: list[str] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        first_column = line.split("\t")[0].strip()
        if line_number == 0 and first_column.lower() in {"gene", "gene_name", "symbol"}:
            continue
        genes.append(first_column)
    if not genes:
        raise ValueError(f"No target genes found in {path}")
    return genes


def _matrix_to_float32_array(matrix: Any) -> np.ndarray:
    """把 AnnData 的 dense/sparse/matrix 表达矩阵转换为 float32 NumPy 数组。"""

    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("Expression matrix must be two-dimensional")
    return array


def select_expression_matrix(data: ad.AnnData) -> tuple[Any, str, list[str]]:
    """按 counts layer、raw.X、X 的优先级选择表达矩阵，并返回来源说明。"""

    if "counts" in data.layers:
        return data.layers["counts"], "layers[counts]", []
    if data.raw is not None:
        return data.raw.X, "raw.X", []
    return data.X, "X", ["No counts layer or raw.X found; using adata.X"]


def align_matrix_to_target_genes(
    matrix: Any,
    source_gene_names: list[str],
    target_gene_names: list[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    """把真实数据基因列对齐到 scFoundation 目标顺序，缺失基因补 0。"""

    if len(set(target_gene_names)) != len(target_gene_names):
        raise ValueError("Target gene names contain duplicates")
    source_index = {str(gene): index for index, gene in enumerate(source_gene_names)}
    matched_source_indices: list[int] = []
    matched_target_indices: list[int] = []
    missing_genes: list[str] = []
    for target_index, gene in enumerate(target_gene_names):
        if gene in source_index:
            matched_source_indices.append(source_index[gene])
            matched_target_indices.append(target_index)
        else:
            missing_genes.append(gene)

    if not matched_source_indices:
        raise ValueError("No source genes overlap with scFoundation target genes")

    n_cells = int(matrix.shape[0])
    aligned = np.zeros((n_cells, len(target_gene_names)), dtype=np.float32)
    selected = matrix[:, matched_source_indices]
    aligned[:, matched_target_indices] = _matrix_to_float32_array(selected)
    overlap = {
        "source_gene_count": len(source_gene_names),
        "target_gene_count": len(target_gene_names),
        "matched_genes": len(matched_source_indices),
        "missing_genes": len(missing_genes),
        "overlap_ratio": len(matched_source_indices) / len(target_gene_names),
        "missing_gene_examples": missing_genes[:20],
    }
    return aligned, overlap


def validate_custom_dataset(
    dataset: dict[str, np.ndarray], expected_gene_count: int = 19_264
) -> None:
    """校验自定义 npz 数据集字段、形状和标签范围。"""

    required = {"X_train", "y_train", "X_test", "y_test", "class_names", "gene_names"}
    missing = required - set(dataset)
    if missing:
        raise ValueError(f"Custom dataset is missing fields: {sorted(missing)}")
    x_train = dataset["X_train"]
    x_test = dataset["X_test"]
    y_train = dataset["y_train"]
    y_test = dataset["y_test"]
    class_names = dataset["class_names"]
    if x_train.ndim != 2 or x_test.ndim != 2:
        raise ValueError("X_train and X_test must be two-dimensional")
    if y_train.ndim != 1 or y_test.ndim != 1:
        raise ValueError("y_train and y_test must be one-dimensional")
    if x_train.shape[0] != y_train.shape[0] or x_test.shape[0] != y_test.shape[0]:
        raise ValueError("Expression matrix and label lengths differ")
    if x_train.shape[1] != x_test.shape[1]:
        raise ValueError("Train and test gene dimensions differ")
    if x_train.shape[1] != expected_gene_count:
        raise ValueError(
            f"Expected {expected_gene_count} genes, found {x_train.shape[1]}"
        )
    labels = np.concatenate([y_train, y_test])
    if labels.size and (labels.min() < 0 or labels.max() >= len(class_names)):
        raise ValueError("Label index is out of class_names range")


def prepare_custom_pbmc_dataset(
    input_path: Path,
    output_path: Path,
    gene_index_path: Path,
    label_column: str = PBMC_LABEL_COLUMN,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """把真实 PBMC h5ad 转换为本项目统一使用的自定义 npz 数据集。"""

    data = ad.read_h5ad(input_path)
    if label_column not in data.obs:
        raise ValueError(f"Label column {label_column!r} was not found in {input_path}")
    expression_matrix, matrix_source, warnings = select_expression_matrix(data)
    labels_text = np.asarray([str(value) for value in data.obs[label_column].tolist()])
    class_names = np.asarray(sorted(set(labels_text)), dtype=object)
    if class_names.size < 2:
        raise ValueError("At least two cell types are required for classification")
    label_to_index = {name: index for index, name in enumerate(class_names)}
    labels = np.asarray([label_to_index[value] for value in labels_text], dtype=np.int64)

    target_genes = read_target_genes(gene_index_path)
    source_genes = [str(value) for value in data.raw.var_names] if data.raw is not None and matrix_source == "raw.X" else [str(value) for value in data.var_names]
    aligned, overlap = align_matrix_to_target_genes(
        expression_matrix,
        source_gene_names=source_genes,
        target_gene_names=target_genes,
    )
    x_train, x_test, y_train, y_test = train_test_split(
        aligned,
        labels,
        test_size=test_size,
        stratify=labels,
        random_state=random_state,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        X_train=x_train,
        y_train=y_train,
        X_test=x_test,
        y_test=y_test,
        class_names=class_names,
        gene_names=np.asarray(target_genes, dtype=object),
    )
    validate_custom_dataset(
        dict(np.load(output_path, allow_pickle=True)),
        expected_gene_count=len(target_genes),
    )

    overlap = {
        **overlap,
        "input_path": str(input_path),
        "matrix_source": matrix_source,
        "label_column": label_column,
        "warnings": warnings,
    }
    (output_path.parent / "gene_overlap.json").write_text(
        json.dumps(overlap, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "label_column": label_column,
        "matrix_source": matrix_source,
        "n_cells": int(aligned.shape[0]),
        "n_genes": int(aligned.shape[1]),
        "n_classes": int(class_names.size),
        "train_cells": int(x_train.shape[0]),
        "test_cells": int(x_test.shape[0]),
        "warnings": warnings,
        "gene_overlap": overlap,
    }
