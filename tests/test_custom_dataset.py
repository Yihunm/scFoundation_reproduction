"""测试真实 PBMC 自定义数据集的读取、基因对齐和标准格式保存。"""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from scfoundation_repro.custom_dataset import (
    align_matrix_to_target_genes,
    prepare_custom_pbmc_dataset,
    read_target_genes,
    validate_custom_dataset,
)


def test_read_target_genes_reads_official_first_column(tmp_path: Path):
    """官方基因索引文件的第一列应被解析为 scFoundation 目标基因顺序。"""

    gene_file = tmp_path / "genes.tsv"
    gene_file.write_text("gene\tidx\nGATA1\t0\nMS4A1\t1\n", encoding="utf-8")

    assert read_target_genes(gene_file) == ["GATA1", "MS4A1"]


def test_align_matrix_to_target_genes_fills_missing_genes_with_zero():
    """真实数据缺失的 scFoundation 基因应保留为 0，已有基因按目标顺序重排。"""

    matrix = np.array([[1, 2], [3, 4]], dtype=np.float32)
    aligned, overlap = align_matrix_to_target_genes(
        matrix,
        source_gene_names=["MS4A1", "GATA1"],
        target_gene_names=["GATA1", "CD3D", "MS4A1"],
    )

    np.testing.assert_array_equal(aligned, [[2, 0, 1], [4, 0, 3]])
    assert overlap["matched_genes"] == 2
    assert overlap["missing_genes"] == 1
    assert overlap["overlap_ratio"] == 2 / 3


def test_prepare_custom_pbmc_dataset_writes_npz_and_overlap_summary(tmp_path: Path):
    """带 cell_type 标签的 h5ad 应被转换为统一 npz，并写出基因重叠报告。"""

    input_path = tmp_path / "pbmc.h5ad"
    gene_file = tmp_path / "genes.tsv"
    output_path = tmp_path / "processed" / "pbmc10k_custom.npz"
    gene_file.write_text("gene\tidx\nGATA1\t0\nCD3D\t1\nMS4A1\t2\n", encoding="utf-8")
    adata = ad.AnnData(
        X=np.zeros((6, 2), dtype=np.float32),
        obs=pd.DataFrame(
            {"cell_type": ["B", "T", "B", "T", "B", "T"]},
            index=[f"cell{i}" for i in range(6)],
        ),
        var=pd.DataFrame(index=["MS4A1", "GATA1"]),
    )
    adata.layers["counts"] = np.array(
        [[2, 1], [1, 4], [3, 1], [1, 5], [4, 1], [1, 6]], dtype=np.float32
    )
    adata.write_h5ad(input_path)

    summary = prepare_custom_pbmc_dataset(
        input_path=input_path,
        output_path=output_path,
        gene_index_path=gene_file,
        test_size=0.5,
        random_state=7,
    )
    dataset = dict(np.load(output_path, allow_pickle=True))
    validate_custom_dataset(dataset, expected_gene_count=3)

    assert summary["label_column"] == "cell_type"
    assert summary["matrix_source"] == "layers[counts]"
    assert dataset["X_train"].shape == (3, 3)
    assert dataset["X_test"].shape == (3, 3)
    assert set(dataset["class_names"].tolist()) == {"B", "T"}
    assert (output_path.parent / "gene_overlap.json").exists()
