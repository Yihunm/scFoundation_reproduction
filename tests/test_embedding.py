"""测试自定义数据集进入 scFoundation 前后的 embedding 辅助逻辑。"""

import numpy as np
import torch

from scfoundation_repro.embedding import pool_cell_embeddings, prepare_batch_cells


def test_prepare_batch_cells_normalizes_each_cell_and_appends_tokens():
    """批量前处理应对每个细胞复用单细胞归一化，并追加两个读深度 token。"""

    prepared = prepare_batch_cells(
        np.array([[0, 10, 30], [5, 5, 0]], dtype=np.float32),
        target_resolution=4.0,
    )

    assert prepared.shape == (2, 5)
    assert np.all(prepared[:, -2] == 4.0)
    assert np.isclose(prepared[0, -1], np.log10(40.0))
    assert np.isclose(prepared[1, -1], np.log10(10.0))


def test_prepare_batch_cells_rejects_empty_cells():
    """总 count 为 0 的细胞不能进入模型，应给出包含行号的错误。"""

    try:
        prepare_batch_cells(np.array([[0, 0, 0]], dtype=np.float32))
    except ValueError as exc:
        assert "row 0" in str(exc)
    else:
        raise AssertionError("empty cell was accepted")


def test_pool_cell_embeddings_concatenates_two_tokens_max_and_mean():
    """池化逻辑应与官方 pool_type=all 保持一致，输出维度为 hidden_dim 的 4 倍。"""

    gene_embedding = torch.tensor(
        [
            [
                [1.0, 2.0],
                [3.0, 1.0],
                [10.0, 20.0],
                [30.0, 40.0],
            ]
        ]
    )

    pooled = pool_cell_embeddings(gene_embedding)

    np.testing.assert_array_equal(
        pooled.numpy(),
        [[30.0, 40.0, 10.0, 20.0, 3.0, 2.0, 2.0, 1.5]],
    )
