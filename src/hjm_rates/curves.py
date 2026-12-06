"""Deterministic initial forward curves and bond-price identities."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FlatForwardCurve:
    rate: float = 0.03

    def forward(self, maturities):
        t = np.asarray(maturities, dtype=float)
        if np.any(t < 0):
            raise ValueError("Maturities must be non-negative")
        return np.full_like(t, self.rate, dtype=float)

    def discount(self, maturities):
        t = np.asarray(maturities, dtype=float)
        if np.any(t < 0):
            raise ValueError("Maturities must be non-negative")
        return np.exp(-self.rate * t)


def bond_price_from_forwards(maturities, forwards, valuation_time=0.0):
    """P(t,T)=exp(-integral_t^T f(t,u)du), trapezoidal quadrature.

    Maturity grid must include valuation_time and target maturity.
    """
    t = np.asarray(maturities, dtype=float)
    f = np.asarray(forwards, dtype=float)
    if t.ndim != 1 or f.shape != t.shape or len(t) < 2:
        raise ValueError("Matching one-dimensional arrays of length >= 2 required")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(f)):
        raise ValueError("Non-finite input")
    if not np.all(np.diff(t) > 0) or not np.isclose(t[0], valuation_time):
        raise ValueError("Grid must increase strictly and start at valuation_time")
    return float(np.exp(-np.trapezoid(f, t))) if hasattr(np, "trapezoid") else float(np.exp(-np.trapz(f, t)))


class LogLinearDiscountCurve:
    """Positive discount nodes with piecewise constant instantaneous forwards.

    Extrapolation is deliberately rejected; negative forwards are permitted.
    At interior knots the forward is the right-hand derivative.
    """

    def __init__(self, maturities, discounts):
        t = np.asarray(maturities, dtype=float)
        p = np.asarray(discounts, dtype=float)
        if (t.ndim != 1 or t.size < 2 or p.shape != t.shape
                or not np.all(np.isfinite(t)) or not np.all(np.isfinite(p))
                or t[0] != 0 or p[0] != 1 or np.any(np.diff(t) <= 0)
                or np.any(p <= 0)):
            raise ValueError("Require increasing finite nodes starting at (0, 1)")
        self._t = t.copy()
        self._logp = np.log(p)
        self._f = -np.diff(self._logp) / np.diff(t)

    def _query(self, maturities):
        t = np.asarray(maturities, dtype=float)
        if not np.all(np.isfinite(t)) or np.any(t < 0) or np.any(t > self._t[-1]):
            raise ValueError("Maturity outside curve domain")
        return t

    def discount(self, maturities):
        return np.exp(np.interp(self._query(maturities), self._t, self._logp))

    def forward(self, maturities):
        t = self._query(maturities)
        i = np.minimum(np.searchsorted(self._t, t, side="right") - 1, len(self._f) - 1)
        return self._f[i]
