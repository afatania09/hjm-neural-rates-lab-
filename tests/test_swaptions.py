import numpy as np
import pytest
from hjm_rates import FlatForwardCurve, GaussianHJM
from hjm_rates.bond_options import zero_coupon_bond_option
from hjm_rates.swaptions import european_swaption_mc

def test_single_payment_analytic():
    model = GaussianHJM((0.015, 0.008), (0.2, 0.0))
    curve = FlatForwardCurve(0.03)
    k = 0.03
    mc = european_swaption_mc(model, curve, 2, [3], [1], k, n_paths=60000)
    exact = (1+k)*zero_coupon_bond_option(model, curve, 2, 3, 1/(1+k), "put")
    assert abs(mc.price-exact) <= 5*mc.standard_error + 1e-12

def test_payer_receiver_parity():
    model = GaussianHJM((0.015, 0.008), (0.2, 0.0))
    curve = FlatForwardCurve(0.03)
    t = [3, 4, 5, 6]
    k = 0.035
    a = european_swaption_mc(model, curve, 2, t, [1]*4, k)
    b = european_swaption_mc(model, curve, 2, t, [1]*4, k, payer=False)
    exact = curve.discount(2)-curve.discount(6)-k*sum(curve.discount(x) for x in t)
    assert abs(a.price-b.price-exact) <= 5*(a.standard_error+b.standard_error)

def test_deterministic():
    model = GaussianHJM((0.0,), (0.0,))
    curve = FlatForwardCurve(0.03)
    result = european_swaption_mc(model, curve, 1, [2, 3], [1, 1], 0.01)
    exact = curve.discount(1)-curve.discount(3)-0.01*(curve.discount(2)+curve.discount(3))
    assert result.price == pytest.approx(exact)
    assert result.standard_error < 1e-14

def test_invalid_schedule():
    with pytest.raises(ValueError):
        european_swaption_mc(GaussianHJM(), FlatForwardCurve(), 2, [3, 2], [1, 1], 0.03)
