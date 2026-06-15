from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def load_pickle_records(path: Path) -> tuple[np.ndarray, np.ndarray]:
    embeddings: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with path.open("rb") as handle:
        while True:
            try:
                record = pickle.load(handle)
            except EOFError:
                break
            embeddings.append(np.asarray(record["emb"]))
            labels.append(np.asarray(record["label"]))
    if not embeddings:
        raise ValueError(f"No records found in {path}")
    scores = np.vstack(embeddings)
    targets = np.concatenate(labels)
    if scores.shape[0] != targets.shape[0]:
        raise ValueError("Prediction and label lengths differ")
    return scores, targets


def compute_metrics(
    labels: np.ndarray, predictions: np.ndarray, class_names: np.ndarray
) -> dict:
    if labels.shape != predictions.shape:
        raise ValueError("Label and prediction shapes differ")
    report = classification_report(
        labels,
        predictions,
        labels=np.arange(len(class_names)),
        target_names=[str(name) for name in class_names],
        output_dict=True,
        zero_division=0,
    )
    return {
        "n_samples": int(labels.size),
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "weighted_f1": float(f1_score(labels, predictions, average="weighted")),
        "per_class": report,
    }


def align_prediction_records(
    scores: np.ndarray,
    embedded_labels: np.ndarray,
    official_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if scores.shape[0] != embedded_labels.shape[0]:
        raise ValueError("Prediction and embedded-label lengths differ")
    if embedded_labels.shape[0] < official_labels.shape[0]:
        raise ValueError("Prediction records are shorter than the official test labels")
    test_size = official_labels.shape[0]
    aligned_scores = scores[-test_size:]
    aligned_labels = embedded_labels[-test_size:]
    if not np.array_equal(aligned_labels, official_labels):
        raise ValueError("Trailing embedded labels differ from official test labels")
    return aligned_scores, aligned_labels


def reproduce_dataset(
    prediction_path: Path,
    label_path: Path,
    class_name_path: Path,
    output_dir: Path,
    dataset_name: str,
) -> dict:
    scores, embedded_labels = load_pickle_records(prediction_path)
    official_labels = np.load(label_path)
    class_names = np.load(class_name_path, allow_pickle=True)
    try:
        scores, embedded_labels = align_prediction_records(
            scores, embedded_labels, official_labels
        )
    except ValueError as exc:
        raise ValueError(f"{dataset_name}: {exc}") from exc
    predictions = np.argmax(scores, axis=1)
    if predictions.max(initial=0) >= len(class_names):
        raise ValueError(f"{dataset_name}: prediction class index is out of range")

    metrics = compute_metrics(official_labels, predictions, class_names)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report = classification_report(
        official_labels,
        predictions,
        labels=np.arange(len(class_names)),
        target_names=[str(name) for name in class_names],
        zero_division=0,
    )
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    pd.DataFrame(
        {"true": class_names[official_labels], "predicted": class_names[predictions]}
    ).to_csv(output_dir / "predictions.csv", index=False)

    matrix = confusion_matrix(
        official_labels, predictions, labels=np.arange(len(class_names))
    )
    figure_width = max(8, len(class_names) * 0.8)
    fig, ax = plt.subplots(figsize=(figure_width, figure_width))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"scFoundation {dataset_name} confusion matrix")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    return metrics
