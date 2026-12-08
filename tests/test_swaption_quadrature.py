from types import SimpleNamespace

import numpy as np
import pytest

from hjm_rates.curves import FlatForwardCurve
from hjm_rates.swaption_quadrature import swaption_quadrature
from hjm_rates.swaptions import european_swaption_mc


def test_two_factor_benchmark():
    model = SimpleNamespace(amplitudes=[.01, .008], decays=[.1, .4])
    curve = FlatForwardCurve(.03)
    t = np.arange(2., 7.)
    dt = np.ones(5)
    args = (model, curve, 1., t, dt, .03)
    payer = swaption_quadrature(*args, order=64)
    receiver = swaption_quadrature(*args, payer=False, order=64)
    assert payer - receiver == pytest.approx(
        curve.discount(1.) - curve.discount(t[-1]) - .03*sum(curve.discount(t)),
        abs=1e-12,
    )
    mc = european_swaption_mc(*args, n_paths=100000)
    assert abs(mc.price - payer) < 5*mc.standard_error + 0.0003


def test_zero_volatility():
    model = SimpleNamespace(amplitudes=[0.], decays=[0.])
    curve = FlatForwardCurve(.03)
    assert swaption_quadrature(model, curve, 1., [2.], [1.], .02) == pytest.approx(
        curve.discount(1.) - 1.02*curve.discount(2.)
    )
