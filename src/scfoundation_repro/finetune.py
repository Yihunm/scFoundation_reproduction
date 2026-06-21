"""在冻结 scFoundation embedding 上训练和评估轻量细胞类型分类器。"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.neural_network import MLPClassifier


def instantiate_classifier(kind: str):
    """按名称创建轻量分类器，默认主方案是 LogisticRegression。"""

    normalized = kind.lower()
    if normalized == "logistic":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
    if normalized == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(128,),
            activation="relu",
            alpha=1e-4,
            max_iter=300,
            random_state=42,
        )
    raise ValueError("classifier must be one of: logistic, mlp")


def train_lightweight_classifier(
    x_train: np.ndarray, y_train: np.ndarray, kind: str = "logistic"
):
    """使用 scFoundation embedding 和细胞类型标签训练下游分类器。"""

    if x_train.ndim != 2:
        raise ValueError("x_train must be two-dimensional")
    if y_train.ndim != 1 or x_train.shape[0] != y_train.shape[0]:
        raise ValueError("x_train and y_train lengths differ")
    classifier = instantiate_classifier(kind)
    classifier.fit(x_train, y_train)
    return classifier


def evaluate_classifier(
    classifier,
    x_test: np.ndarray,
    y_test: np.ndarray,
    class_names: np.ndarray,
) -> dict:
    """在测试集 embedding 上计算总体指标和逐类别指标。"""

    predictions = classifier.predict(x_test)
    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(len(class_names)),
        target_names=[str(name) for name in class_names],
        output_dict=True,
        zero_division=0,
    )
    return {
        "n_samples": int(y_test.size),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        "weighted_f1": float(f1_score(y_test, predictions, average="weighted")),
        "per_class": report,
    }


def save_classifier_outputs(
    classifier,
    x_test: np.ndarray,
    y_test: np.ndarray,
    class_names: np.ndarray,
    model_path: Path,
    result_dir: Path,
) -> dict:
    """保存模型文件、指标、分类报告、预测表和混淆矩阵。"""

    model_path.parent.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, model_path)

    predictions = classifier.predict(x_test)
    metrics = evaluate_classifier(classifier, x_test, y_test, class_names)
    (result_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(len(class_names)),
        target_names=[str(name) for name in class_names],
        zero_division=0,
    )
    (result_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    pd.DataFrame(
        {
            "true": class_names[y_test],
            "predicted": class_names[predictions],
        }
    ).to_csv(result_dir / "predictions.csv", index=False)

    matrix = confusion_matrix(y_test, predictions, labels=np.arange(len(class_names)))
    figure_width = max(6, len(class_names) * 0.8)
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
    ax.set_title("Custom PBMC lightweight classifier confusion matrix")
    fig.tight_layout()
    fig.savefig(result_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    return metrics


def train_and_save_classifier(
    dataset_path: Path,
    embedding_dir: Path,
    model_dir: Path,
    result_root: Path,
    kind: str = "logistic",
) -> dict:
    """从磁盘读取 embedding 和标签，训练分类器并保存全部微调结果。"""

    dataset = np.load(dataset_path, allow_pickle=True)
    x_train = np.load(embedding_dir / "train_embeddings.npy")
    x_test = np.load(embedding_dir / "test_embeddings.npy")
    y_train_path = embedding_dir / "y_train.npy"
    y_test_path = embedding_dir / "y_test.npy"
    y_train = np.load(y_train_path) if y_train_path.exists() else dataset["y_train"]
    y_test = np.load(y_test_path) if y_test_path.exists() else dataset["y_test"]
    classifier = train_lightweight_classifier(x_train, y_train, kind=kind)
    model_name = (
        "logistic_classifier.joblib" if kind == "logistic" else "mlp_classifier.joblib"
    )
    return save_classifier_outputs(
        classifier=classifier,
        x_test=x_test,
        y_test=y_test,
        class_names=dataset["class_names"],
        model_path=model_dir / model_name,
        result_dir=result_root / kind,
    )
