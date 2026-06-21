"""冻结 scFoundation 后，为自定义细胞表达矩阵批量提取 3072 维 embedding。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

from scfoundation_repro.device import resolve_device
from scfoundation_repro.model_smoke import prepare_single_cell


def prepare_batch_cells(
    raw_counts: np.ndarray, target_resolution: float = 4.0
) -> np.ndarray:
    """批量复用单细胞预处理，把每个细胞转换为 scFoundation 输入。"""

    counts = np.asarray(raw_counts, dtype=np.float32)
    if counts.ndim != 2:
        raise ValueError("raw_counts must be a two-dimensional matrix")
    prepared_rows = []
    for row_index, row in enumerate(counts):
        try:
            prepared_rows.append(prepare_single_cell(row, target_resolution))
        except ValueError as exc:
            raise ValueError(f"Invalid cell at row {row_index}: {exc}") from exc
    return np.vstack(prepared_rows).astype(np.float32)


def pool_cell_embeddings(gene_embedding: torch.Tensor) -> torch.Tensor:
    """按官方 pool_type=all 方式拼接 token、max pooling 和 mean pooling。"""

    return torch.cat(
        [
            gene_embedding[:, -1, :],
            gene_embedding[:, -2, :],
            torch.max(gene_embedding[:, :-2, :], dim=1).values,
            torch.mean(gene_embedding[:, :-2, :], dim=1),
        ],
        dim=1,
    )


def _import_official_model_helpers(root: Path):
    """延迟导入官方模型函数，避免普通单元测试被大模型依赖拖慢。"""

    official_model_dir = root / "official" / "model"
    for path in (root, official_model_dir):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)
    from official.model.load import gatherData, load_model_frommmf  # noqa: WPS433

    return gatherData, load_model_frommmf


def extract_embeddings_from_counts(
    counts: np.ndarray,
    checkpoint_path: Path,
    project_root: Path,
    device: str = "auto",
    batch_size: int = 4,
    target_resolution: float = 4.0,
) -> np.ndarray:
    """加载官方 cell encoder，在冻结参数的情况下批量生成细胞 embedding。"""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    selected_device = resolve_device(device, torch.cuda.is_available())
    torch_device = torch.device(selected_device)
    gatherData, load_model_frommmf = _import_official_model_helpers(project_root)
    model, config = load_model_frommmf(
        str(checkpoint_path), key="cell", device=selected_device
    )
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    embeddings: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, counts.shape[0], batch_size):
            batch = counts[start : start + batch_size]
            prepared = prepare_batch_cells(batch, target_resolution=target_resolution)
            values = torch.from_numpy(prepared).to(torch_device)
            value_labels = values > 0
            encoded_values, padding = gatherData(
                values, value_labels, config["pad_token_id"]
            )
            gene_ids = torch.arange(values.shape[1], device=torch_device).repeat(
                values.shape[0], 1
            )
            position_ids, _ = gatherData(gene_ids, value_labels, config["pad_token_id"])
            tokens = model.token_emb(
                torch.unsqueeze(encoded_values, 2).float(), output_weight=0
            )
            tokens += model.pos_emb(position_ids)
            gene_embedding = model.encoder(tokens, padding)
            pooled = pool_cell_embeddings(gene_embedding)
            embeddings.append(pooled.detach().cpu().numpy().astype(np.float32))
    return np.vstack(embeddings)


def load_limited_dataset_arrays(
    dataset_path: Path,
    max_train: int | None = None,
    max_test: int | None = None,
) -> dict[str, np.ndarray]:
    """读取自定义数据集，并可按相同范围截断表达矩阵和标签。"""

    dataset = np.load(dataset_path, allow_pickle=True)
    x_train = dataset["X_train"]
    y_train = dataset["y_train"]
    x_test = dataset["X_test"]
    y_test = dataset["y_test"]
    if max_train is not None:
        if max_train <= 0:
            raise ValueError("max_train must be positive")
        x_train = x_train[:max_train]
        y_train = y_train[:max_train]
    if max_test is not None:
        if max_test <= 0:
            raise ValueError("max_test must be positive")
        x_test = x_test[:max_test]
        y_test = y_test[:max_test]
    return {
        "X_train": x_train,
        "y_train": y_train,
        "X_test": x_test,
        "y_test": y_test,
    }


def extract_and_save_embeddings(
    dataset_path: Path,
    output_dir: Path,
    checkpoint_path: Path,
    project_root: Path,
    device: str = "auto",
    batch_size: int = 4,
    max_train: int | None = None,
    max_test: int | None = None,
) -> dict[str, object]:
    """读取自定义 npz，分别提取训练集和测试集 embedding 并保存为 .npy。"""

    dataset = load_limited_dataset_arrays(
        dataset_path, max_train=max_train, max_test=max_test
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    train_embeddings = extract_embeddings_from_counts(
        dataset["X_train"],
        checkpoint_path=checkpoint_path,
        project_root=project_root,
        device=device,
        batch_size=batch_size,
    )
    test_embeddings = extract_embeddings_from_counts(
        dataset["X_test"],
        checkpoint_path=checkpoint_path,
        project_root=project_root,
        device=device,
        batch_size=batch_size,
    )
    np.save(output_dir / "train_embeddings.npy", train_embeddings)
    np.save(output_dir / "test_embeddings.npy", test_embeddings)
    np.save(output_dir / "y_train.npy", dataset["y_train"])
    np.save(output_dir / "y_test.npy", dataset["y_test"])
    return {
        "train_shape": list(train_embeddings.shape),
        "test_shape": list(test_embeddings.shape),
        "train_labels": int(dataset["y_train"].shape[0]),
        "test_labels": int(dataset["y_test"].shape[0]),
        "output_dir": str(output_dir),
    }
