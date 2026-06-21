"""测试自定义 PBMC embedding 上的轻量分类器训练和结果保存。"""

from pathlib import Path

import numpy as np

from scfoundation_repro.finetune import (
    evaluate_classifier,
    instantiate_classifier,
    save_classifier_outputs,
    train_lightweight_classifier,
)


def test_instantiate_classifier_supports_logistic_and_mlp():
    """主分类器和可选 MLP 分类器都应能通过名称创建。"""

    assert instantiate_classifier("logistic").__class__.__name__ == "LogisticRegression"
    assert instantiate_classifier("mlp").__class__.__name__ == "MLPClassifier"


def test_train_logistic_classifier_predicts_separable_embeddings():
    """LogisticRegression 应能在 scFoundation embedding 形式的特征上完成训练。"""

    x_train = np.array(
        [[0.0, 0.1], [0.2, 0.0], [4.0, 4.1], [4.2, 4.0]], dtype=np.float32
    )
    y_train = np.array([0, 0, 1, 1])
    classifier = train_lightweight_classifier(x_train, y_train, kind="logistic")

    predictions = classifier.predict(np.array([[0.1, 0.0], [4.1, 4.2]], dtype=np.float32))

    np.testing.assert_array_equal(predictions, [0, 1])


def test_save_classifier_outputs_writes_report_metrics_predictions_and_model(tmp_path: Path):
    """分类器评估应写出报告、指标、预测表、混淆矩阵和模型文件。"""

    x_train = np.array(
        [[0.0, 0.1], [0.2, 0.0], [4.0, 4.1], [4.2, 4.0]], dtype=np.float32
    )
    y_train = np.array([0, 0, 1, 1])
    x_test = np.array([[0.1, 0.0], [4.1, 4.2]], dtype=np.float32)
    y_test = np.array([0, 1])
    class_names = np.array(["B", "T"])
    classifier = train_lightweight_classifier(x_train, y_train, kind="logistic")

    metrics = evaluate_classifier(classifier, x_test, y_test, class_names)
    save_classifier_outputs(
        classifier=classifier,
        x_test=x_test,
        y_test=y_test,
        class_names=class_names,
        model_path=tmp_path / "models" / "logistic_classifier.joblib",
        result_dir=tmp_path / "results" / "logistic",
    )

    assert metrics["accuracy"] == 1.0
    assert (tmp_path / "models" / "logistic_classifier.joblib").exists()
    assert (tmp_path / "results" / "logistic" / "metrics.json").exists()
    assert (tmp_path / "results" / "logistic" / "classification_report.txt").exists()
    assert (tmp_path / "results" / "logistic" / "predictions.csv").exists()
    assert (tmp_path / "results" / "logistic" / "confusion_matrix.png").exists()
