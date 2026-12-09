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
