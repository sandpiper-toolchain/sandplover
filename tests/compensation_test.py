"""Deterministic baseline for the compensation statistic."""

import numpy as np

from sandplover.strat import compute_compensation


def test_compensation_of_alternating_deposition():
    # The first deposit favors the right column; the second favors the left.
    # Each one-step deposit has a spatial standard deviation of 1, but their
    # combined thickness is 4 in both columns, so its deviation is zero.
    surfaces = np.array([[0.0, 0.0], [1.0, 3.0], [4.0, 4.0]])

    sigmas, windows = compute_compensation(surfaces)

    # The routine normalizes one-step deposits by 4 / 3 (total aggradation
    # divided by number of surfaces). The output order is (0, 1), (0, 2), (1, 2).
    np.testing.assert_array_equal(windows, [1, 2, 1])
    np.testing.assert_allclose(sigmas, [0.75, 0.0, 0.75], atol=1e-12)
