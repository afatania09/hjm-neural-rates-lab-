import pytest
from hjm_rates import FlatForwardCurve, GaussianHJM
from hjm_rates.swaption_risk import curve_dv01_mc, strike_sensitivity_mc


def test_deterministic_strike_sensitivity():
    model = GaussianHJM((0.0,), (0.0,))
    curve = FlatForwardCurve(0.03)
    args = (model, curve, 1, [2, 3], [1, 1], 0.01)
    assert strike_sensitivity_mc(*args) == pytest.approx(
        -curve.discount(2) - curve.discount(3)
    )
    assert strike_sensitivity_mc(*args, payer=False) == pytest.approx(0)
    with pytest.raises(ValueError):
        strike_sensitivity_mc(*args, bump=0)


def test_deterministic_curve_dv01():
    model = GaussianHJM((0.0,), (0.0,))
    curve = FlatForwardCurve(0.03)
    args = (model, curve, 1, [2, 3], [1, 1], 0.01)
    expected = (-curve.discount(1) + 3 * curve.discount(3)
                + 0.01 * (2 * curve.discount(2) + 3 * curve.discount(3))) * 1e-4
    assert curve_dv01_mc(*args) == pytest.approx(expected, rel=1e-6)
    assert curve_dv01_mc(*args, payer=False) == pytest.approx(0)
    with pytest.raises(ValueError):
        curve_dv01_mc(*args, bump=float("nan"))
