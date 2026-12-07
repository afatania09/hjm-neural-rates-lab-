import numpy as np
import pytest

from hjm_rates.curves import FlatForwardCurve
from hjm_rates.multicurve import dual_curve_swap


def test_single_curve_telescopes():
    c = FlatForwardCurve(0.03)
    pv, par = dual_curve_swap(c, c, [1, 2], [2, 3], [1, 1], 0.04)
    annuity = sum(c.discount([2, 3]))
    assert pv == pytest.approx(c.discount(1) - c.discount(3) - 0.04 * annuity)
    assert dual_curve_swap(c, c, [1, 2], [2, 3], [1, 1], par)[0] == pytest.approx(0)


def test_dual_curve_flat_projection():
    d, q = FlatForwardCurve(0.02), FlatForwardCurve(0.04)
    pv, par = dual_curve_swap(d, q, [0, 1], [1, 2], [1, 1], 0.03)
    assert par == pytest.approx(np.expm1(0.04))
    assert pv == pytest.approx(sum(d.discount([1, 2])) * (par - 0.03))


def test_invalid_schedule():
    c = FlatForwardCurve()
    with pytest.raises(ValueError):
        dual_curve_swap(c, c, [0, 0.5], [1, 2], [1, 1], 0.03)
