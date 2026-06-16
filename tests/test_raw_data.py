"""Tests for summarizing official and synthetic raw datasets."""

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from scfoundation_repro.raw_data import summarize_h5ad, summarize_npy_dataset


def test_summarize_h5ad_reports_shape_labels_and_gene_overlap(tmp_path: Path):
    """AnnData summaries should include shape, labels, and gene overlap."""

    path = tmp_path / "tiny.h5ad"
    ad.AnnData(
        X=np.ones((3, 2)),
        obs=pd.DataFrame({"cell_type": ["T", "B", "T"]}, index=["c1", "c2", "c3"]),
        var=pd.DataFrame(index=["CD3D", "MS4A1"]),
    ).write_h5ad(path)

    summary = summarize_h5ad(path, expected_genes={"CD3D", "NKG7"})
    assert summary["n_cells"] == 3
    assert summary["n_genes"] == 2
    assert summary["label_column"] == "cell_type"
    assert summary["label_counts"] == {"T": 2, "B": 1}
    assert summary["expected_gene_overlap"] == 1


def test_summarize_npy_dataset_reports_partitions(tmp_path: Path):
    """Official NumPy split directories should report all partitions."""

    np.save(tmp_path / "data-train-count.npy", np.ones((4, 3)))
    np.save(tmp_path / "data-valid-count.npy", np.ones((2, 3)))
    np.save(tmp_path / "data-test-count.npy", np.ones((1, 3)))
    np.save(tmp_path / "demo-train-label.npy", np.array([0, 1, 0, 1]))
    np.save(tmp_path / "demo-valid-label.npy", np.array([0, 1]))
    np.save(tmp_path / "demo-test-label.npy", np.array([1]))
    np.save(tmp_path / "demo-str_label.npy", np.array(["A", "B"]))

    summary = summarize_npy_dataset(tmp_path)
    assert summary["n_genes"] == 3
    assert summary["partitions"]["train"]["n_cells"] == 4
    assert summary["partitions"]["valid"]["n_cells"] == 2
    assert summary["partitions"]["test"]["n_cells"] == 1
    assert summary["class_names"] == ["A", "B"]
