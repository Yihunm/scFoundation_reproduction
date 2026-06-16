"""Tests for annotation artifact loading and metric reproduction helpers."""

import pickle
from pathlib import Path

import numpy as np

from scfoundation_repro.annotation import (
    align_prediction_records,
    compute_metrics,
    load_pickle_records,
)


def test_load_pickle_records_concatenates_batches(tmp_path: Path):
    """Official prediction files are pickle streams, not a single object."""

    path = tmp_path / "predictions.pkl"
    with path.open("wb") as handle:
        pickle.dump({"emb": np.array([[2.0, 1.0]]), "label": np.array([0])}, handle)
        pickle.dump({"emb": np.array([[1.0, 3.0]]), "label": np.array([1])}, handle)

    scores, labels = load_pickle_records(path)
    np.testing.assert_array_equal(scores, [[2.0, 1.0], [1.0, 3.0]])
    np.testing.assert_array_equal(labels, [0, 1])


def test_compute_metrics_reports_expected_scores():
    """Summary metrics should match known sklearn classification behavior."""

    result = compute_metrics(
        labels=np.array([0, 0, 1, 1]),
        predictions=np.array([0, 1, 1, 1]),
        class_names=np.array(["A", "B"]),
    )
    assert result["accuracy"] == 0.75
    assert round(result["macro_f1"], 6) == 0.733333
    assert result["n_samples"] == 4


def test_align_prediction_records_uses_trailing_test_partition():
    """Pancreas predictions must be sliced like the official notebook."""

    scores = np.arange(12).reshape(6, 2)
    embedded_labels = np.array([9, 9, 9, 0, 1, 0])
    official_labels = np.array([0, 1, 0])
    aligned_scores, aligned_labels = align_prediction_records(
        scores, embedded_labels, official_labels
    )
    np.testing.assert_array_equal(aligned_scores, scores[-3:])
    np.testing.assert_array_equal(aligned_labels, official_labels)
