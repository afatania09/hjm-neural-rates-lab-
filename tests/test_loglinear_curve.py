import numpy as np
import pytest

from hjm_rates.curves import LogLinearDiscountCurve


def test_curve_nodes_and_forward_integral():
    curve = LogLinearDiscountCurve([0, 1, 3], [1, 0.96, 0.85])
    np.testing.assert_allclose(curve.discount([0, 1, 3]), [1, 0.96, 0.85])
    assert curve.discount(2) == pytest.approx(np.sqrt(0.96 * 0.85))
    assert curve.forward(1) == pytest.approx(-np.log(0.85 / 0.96) / 2)


def test_negative_rates_and_domain():
    curve = LogLinearDiscountCurve([0, 1], [1, 1.02])
    assert curve.forward(0.5) < 0
    for t in [-1, 2, np.nan]:
        with pytest.raises(ValueError):
            curve.discount(t)


@pytest.mark.parametrize("t,p", [([0, 0], [1, 0.9]), ([0, 1], [1, 0]), ([1, 2], [1, 0.9])])
def test_invalid_nodes(t, p):
    with pytest.raises(ValueError):
        LogLinearDiscountCurve(t, p)
