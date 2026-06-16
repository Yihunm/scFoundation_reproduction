"""模型冒烟测试使用的单细胞预处理工具。

冒烟测试会从官方数据中取一个真实细胞，并送入预训练 scFoundation 编码器。
这里复现官方 embedding 脚本中的单细胞输入归一化方式。
"""

from __future__ import annotations

import numpy as np


def prepare_single_cell(
    raw_counts: np.ndarray, target_resolution: float = 4.0
) -> np.ndarray:
    """归一化原始 counts，并追加 scFoundation 的 RDA 分辨率 token。"""

    counts = np.asarray(raw_counts, dtype=np.float32)
    total_count = float(counts.sum())
    if total_count <= 0:
        raise ValueError("A cell must have a positive total count")
    # 对齐官方单细胞路径：归一化到 1e4 后再 log1p。
    normalized = np.log1p(counts / total_count * 10_000).astype(np.float32)
    return np.concatenate(
        [
            normalized,
            # scFoundation 需要在末尾追加目标读深 T 和原始读深 S。
            np.asarray(
                [target_resolution, np.log10(total_count)], dtype=np.float32
            ),
        ]
    )
