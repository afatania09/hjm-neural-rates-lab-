"""Deterministic tensor Gauss-Hermite benchmark for small factor counts."""
import numpy as np
from numpy.polynomial.hermite import hermgauss


def swaption_quadrature(model, curve, expiry, payment_times, accruals,
                        strike, payer=True, order=32):
    """Single-curve terminal-measure benchmark; at most three factors."""
    t = np.asarray(payment_times, dtype=float)
    dt = np.asarray(accruals, dtype=float)
    if (t.ndim != 1 or not t.size or dt.shape != t.shape
            or not np.isfinite(expiry) or expiry < 0
            or not np.isfinite(strike) or not np.all(np.isfinite(t))
            or not np.all(np.isfinite(dt)) or np.any(dt <= 0)
            or np.any(np.diff(np.r_[expiry, t]) <= 0)):
        raise ValueError("Invalid schedule")
    n = len(model.amplitudes)
    if not 1 <= n <= 3 or not isinstance(order, int) or not 2 <= order <= 64:
        raise ValueError("Require 1-3 factors and order 2-64")
    ps = float(curve.discount(expiry))
    p = np.asarray(curve.discount(t), dtype=float)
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
    nodes, weights = hermgauss(order)
    z = np.stack(np.meshgrid(*([nodes]*n), indexing="ij"), axis=-1).reshape(-1, n)
    w = np.prod(np.stack(np.meshgrid(*([weights]*n), indexing="ij"), axis=-1), axis=-1).ravel()
    bonds = p/ps * np.exp(np.sqrt(2)*z@l - np.sum(l*l, axis=0)/2)
    swap = 1-bonds[:, -1]-strike*(bonds@dt)
    return float(ps * (w @ np.maximum(swap if payer else -swap, 0)) / np.pi**(n/2))
