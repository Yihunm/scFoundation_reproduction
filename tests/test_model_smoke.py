"""Tests for preprocessing one cell before model smoke inference."""

import numpy as np

from scfoundation_repro.model_smoke import prepare_single_cell


def test_prepare_single_cell_normalizes_and_appends_resolution_tokens():
    """Single-cell preprocessing must append target and original count tokens."""

    prepared = prepare_single_cell(np.array([0.0, 10.0, 30.0]), target_resolution=4.0)
    assert prepared.shape == (5,)
    assert prepared[0] == 0
    assert prepared[1] > 0
    assert prepared[2] > prepared[1]
    assert prepared[-2] == 4.0
    assert np.isclose(prepared[-1], np.log10(40.0))
