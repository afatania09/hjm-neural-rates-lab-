"""Deterministic dual-curve swap benchmark; no stochastic basis model."""
import numpy as np


def dual_curve_swap(discount_curve, projection_curve, starts, ends, accruals, strike):
    """Unit-notional payer PV and par rate for aligned floating/fixed periods.

    Projection pseudo-discount ratios imply simple forward rates; discounting
    uses a separate curve. No fixing, payment lag or day-count conversion.
    """
    s, t, a = (np.asarray(x, dtype=float) for x in (starts, ends, accruals))
    if (s.ndim != 1 or not s.size or t.shape != s.shape or a.shape != s.shape
            or not all(np.all(np.isfinite(x)) for x in (s, t, a))
            or np.any(s < 0) or np.any(t <= s) or np.any(a <= 0)
            or np.any(s[1:] < t[:-1]) or not np.isfinite(strike)):
        raise ValueError("Invalid swap schedule or strike")
    p = np.asarray(discount_curve.discount(t))
    q0 = np.asarray(projection_curve.discount(s))
    q1 = np.asarray(projection_curve.discount(t))
    if any(x.shape != t.shape or np.any(~np.isfinite(x)) or np.any(x <= 0)
           for x in (p, q0, q1)):
        raise ValueError("Invalid curve discounts")
    annuity = float(p @ a)
    floating = float(p @ (q0 / q1 - 1))
    return floating - strike * annuity, floating / annuity
