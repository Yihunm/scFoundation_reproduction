"""Small preprocessing helper for the model smoke test.

The smoke test uses one real cell from the official data and feeds it through
the pretrained scFoundation encoder. This module mirrors the single-cell input
normalization used by the official embedding script.
"""

from __future__ import annotations

import numpy as np


def prepare_single_cell(
    raw_counts: np.ndarray, target_resolution: float = 4.0
) -> np.ndarray:
    """Normalize raw counts and append scFoundation RDA resolution tokens."""

    counts = np.asarray(raw_counts, dtype=np.float32)
    total_count = float(counts.sum())
    if total_count <= 0:
        raise ValueError("A cell must have a positive total count")
    # Match the official single-cell path: normalize to 1e4 then log1p.
    normalized = np.log1p(counts / total_count * 10_000).astype(np.float32)
    return np.concatenate(
        [
            normalized,
            # scFoundation expects target T and original S tokens at the end.
            np.asarray(
                [target_resolution, np.log10(total_count)], dtype=np.float32
            ),
        ]
    )
