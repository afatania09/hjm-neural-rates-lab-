"""Common-random-number strike sensitivity for European swaptions."""
import numpy as np

from .swaptions import european_swaption_mc


def strike_sensitivity_mc(model, curve, expiry, payment_times, accruals,
                          strike, bump=1e-4, payer=True, n_paths=20000, seed=2026):
    """Central strike derivative per unit notional, not a curve DV01."""
    if not np.isfinite(bump) or bump <= 0:
        raise ValueError("bump must be positive and finite")
    args = (model, curve, expiry, payment_times, accruals)
    up = european_swaption_mc(*args, strike + bump, payer, n_paths, seed)
    down = european_swaption_mc(*args, strike - bump, payer, n_paths, seed)
    return (up.price - down.price) / (2 * bump)


class _ShiftedCurve:
    def __init__(self, curve, shift):
        self.curve = curve
        self.shift = shift

    def discount(self, maturity):
        return self.curve.discount(maturity) * np.exp(-self.shift * maturity)


def curve_dv01_mc(model, curve, expiry, payment_times, accruals,
                  strike, bump=1e-4, payer=True, n_paths=20000, seed=2026):
    """Signed price change per +1bp parallel continuous zero-rate shift.

    Hold model volatility and contractual strike fixed; not recalibrated risk.
    Central differences use identical antithetic draws on both curves.
    """
    if not np.isfinite(bump) or bump <= 0:
        raise ValueError("bump must be positive and finite")
    args = (expiry, payment_times, accruals, strike, payer, n_paths, seed)
    up = european_swaption_mc(model, _ShiftedCurve(curve, bump), *args)
    down = european_swaption_mc(model, _ShiftedCurve(curve, -bump), *args)
    return (up.price - down.price) / (2 * bump) * 1e-4
