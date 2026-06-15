from __future__ import annotations

import numpy as np


def prepare_single_cell(
    raw_counts: np.ndarray, target_resolution: float = 4.0
) -> np.ndarray:
    counts = np.asarray(raw_counts, dtype=np.float32)
    total_count = float(counts.sum())
    if total_count <= 0:
        raise ValueError("A cell must have a positive total count")
    normalized = np.log1p(counts / total_count * 10_000).astype(np.float32)
    return np.concatenate(
        [
            normalized,
            np.asarray(
                [target_resolution, np.log10(total_count)], dtype=np.float32
            ),
        ]
    )
