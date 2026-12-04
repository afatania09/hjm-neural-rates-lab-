"""Single-curve physically settled European swaptions under Gaussian HJM."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class SwaptionEstimate:
    price: float
    standard_error: float

def european_swaption_mc(model, curve, expiry, payment_times, accruals,
                         strike, payer=True, n_paths=20000, seed=2026):
    """Price per unit notional, swap starts at expiry; antithetic pair SE.

    Joint terminal bond log covariance is integrated analytically for
    independent exponential HJM factors. No time discretisation.
    """
    t = np.asarray(payment_times, dtype=float)
    dt = np.asarray(accruals, dtype=float)
    if (t.ndim != 1 or not len(t) or dt.shape != t.shape
            or not np.all(np.isfinite(t)) or not np.all(np.isfinite(dt))
            or not np.isfinite(expiry) or expiry < 0
            or np.any(np.diff(np.r_[expiry, t]) <= 0) or np.any(dt <= 0)
            or not np.isfinite(strike)):
        raise ValueError("Invalid swap schedule, expiry or strike")
    if not isinstance(n_paths, int) or n_paths < 4 or n_paths % 2:
        raise ValueError("n_paths must be even and >=4")
    ps = float(curve.discount(expiry))
    p = np.array([float(curve.discount(x)) for x in t])
    if not np.isfinite(ps) or ps <= 0 or np.any(~np.isfinite(p)) or np.any(p <= 0):
        raise ValueError("Invalid discount factors")
    loads = []
    for a, b in zip(model.amplitudes, model.decays):
        if b == 0:
            loads.append(a * (t-expiry) * np.sqrt(expiry))
        else:
            loads.append(a * (-np.expm1(-b*(t-expiry))) / b
                         * np.sqrt(-np.expm1(-2*b*expiry)/(2*b)))
    l = np.asarray(loads)
    variance = np.sum(l*l, axis=0)
    z = np.random.default_rng(seed).standard_normal((n_paths//2, len(l))) @ l
    def payoff(shock):
        bonds = p/ps * np.exp(shock - variance/2)
        swap = 1-bonds[:, -1]-strike*(bonds @ dt)
        return np.maximum(swap if payer else -swap, 0)
    pairs = ps*(payoff(z)+payoff(-z))/2
    return SwaptionEstimate(float(pairs.mean()),
                            float(pairs.std(ddof=1)/np.sqrt(len(pairs))))
