"""Deterministic discount-curve diagnostics and parallel-shift risk.

All maturities are in years and zero rates are continuously compounded.
These utilities are deliberately independent of stochastic model calibration.
"""
from __future__ import annotations

import numpy as np


def discount_factors(maturities, zero_rates):
    """Return P(0,T)=exp(-T*z(T)); supports scalar or broadcastable arrays."""
    t = np.asarray(maturities, dtype=float)
    z = np.asarray(zero_rates, dtype=float)
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(z)):
        raise ValueError("Maturities and zero rates must be finite")
    if np.any(t < 0):
        raise ValueError("Maturities must be non-negative")
    return np.exp(-t * z)


def instantaneous_forwards(maturities, zero_rates):
    """Estimate f(0,T)=d[T*z(T)]/dT on a strictly increasing maturity grid.

    Interior derivatives use numpy.gradient's second-order nonuniform stencil.
    Endpoint estimates are numerical, not market-observed forwards.
    """
    t = np.asarray(maturities, dtype=float)
    z = np.asarray(zero_rates, dtype=float)
    if t.ndim != 1 or z.shape != t.shape or len(t) < 3:
        raise ValueError("Provide matching one-dimensional grids of >=3 nodes")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(z)):
        raise ValueError("Inputs must be finite")
    if t[0] < 0 or np.any(np.diff(t) <= 0):
        raise ValueError("Maturities must be non-negative and strictly increasing")
    return np.gradient(t * z, t, edge_order=2)


def parallel_shift_pv01(maturities, zero_rates, cashflows, bump=1e-4):
    """Central-difference PV01: PV(z+1bp)-PV(z), per +1bp shift.

    Returns a signed monetary change, not a positive duration convention.
    """
    t = np.asarray(maturities, dtype=float)
    z = np.asarray(zero_rates, dtype=float)
    c = np.asarray(cashflows, dtype=float)
    if t.ndim != 1 or t.shape != z.shape or t.shape != c.shape:
        raise ValueError("Maturities, zero rates and cashflows must match")
    if not np.all(np.isfinite(c)) or not np.isfinite(bump) or bump <= 0:
        raise ValueError("Cashflows must be finite and bump must be positive")
    base = np.sum(c * discount_factors(t, z))
    up = np.sum(c * discount_factors(t, z + bump))
    down = np.sum(c * discount_factors(t, z - bump))
    derivative = (up - down) / (2 * bump)
    return float(base), float(derivative * 1e-4)


def nodewise_pv01(maturities, zero_rates, cashflows):
    """Signed analytic PV sensitivity per +1bp at each cashflow zero-rate node.

    Nodes are independent; no interpolation or market-quote recalibration.
    Summing the sensitivities gives the infinitesimal parallel-shift PV01.
    """
    t = np.asarray(maturities, dtype=float)
    z = np.asarray(zero_rates, dtype=float)
    c = np.asarray(cashflows, dtype=float)
    if t.ndim != 1 or not t.size or t.shape != z.shape or t.shape != c.shape:
        raise ValueError("Require matching nonempty one-dimensional vectors")
    if not np.all(np.isfinite(c)) or np.any(np.diff(t) <= 0):
        raise ValueError("Require finite cashflows and strictly increasing nodes")
    discounted = c * discount_factors(t, z)
    sensitivities = -1e-4 * t * discounted
    if not np.all(np.isfinite(discounted)) or not np.all(np.isfinite(sensitivities)):
        raise ValueError("Nonfinite discounted cashflows or sensitivities")
    return float(discounted.sum()), sensitivities


def interpolated_key_rate_pv01(curve_maturities, zero_rates, cashflow_maturities, cashflows):
    """Analytic signed key-rate PV01 using piecewise linear continuous zero rates.

    Cashflow times need not coincide with curve nodes. Interpolation weights
    distribute the infinitesimal sensitivity to the two adjacent key rates.
    No extrapolation, curve bootstrapping or quote recalibration is assumed.
    """
    nodes, rates, times, amounts = (
        np.asarray(v, dtype=float) for v in
        (curve_maturities, zero_rates, cashflow_maturities, cashflows)
    )
    if (nodes.ndim != 1 or rates.shape != nodes.shape or nodes.size < 2
            or times.ndim != 1 or amounts.shape != times.shape or not times.size
            or not all(np.all(np.isfinite(v)) for v in (nodes,rates,times,amounts))):
        raise ValueError("Require finite nonempty matched vectors and >=2 curve nodes")
    if nodes[0] < 0 or np.any(np.diff(nodes) <= 0):
        raise ValueError("Curve nodes must be nonnegative and strictly increasing")
    if np.any(times < nodes[0]) or np.any(times > nodes[-1]):
        raise ValueError("Cashflow maturities outside the curve are unsupported")
    left=np.clip(np.searchsorted(nodes,times,side="right")-1,0,len(nodes)-2)
    right=left+1
    weight=(times-nodes[left])/(nodes[right]-nodes[left])
    interpolated=(1-weight)*rates[left]+weight*rates[right]
    discounted=amounts*discount_factors(times,interpolated)
    delta=-1e-4*times*discounted
    bucket=np.zeros_like(nodes)
    np.add.at(bucket,left,(1-weight)*delta)
    np.add.at(bucket,right,weight*delta)
    pv=float(discounted.sum())
    if not np.isfinite(pv) or not np.all(np.isfinite(bucket)):
        raise ValueError("Nonfinite interpolated PV or sensitivity")
    return pv,bucket
