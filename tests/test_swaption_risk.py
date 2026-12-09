import pytest
from hjm_rates import FlatForwardCurve, GaussianHJM
from hjm_rates.swaption_risk import strike_sensitivity_mc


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
