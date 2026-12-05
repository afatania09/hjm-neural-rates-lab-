"""One-factor Jamshidian decomposition for nonnegative fixed coupons."""
import numpy as np
from scipy.optimize import brentq
from .bond_options import zero_coupon_bond_option

def jamshidian_swaption(model, curve, expiry, payment_times, accruals, strike, payer=True):
    """Single-curve physical settlement, unit notional, nonnegative strike."""
    t = np.asarray(payment_times, float)
    dt = np.asarray(accruals, float)
    if (len(model.amplitudes) != 1 or t.ndim != 1 or not t.size
        or dt.shape != t.shape or not np.all(np.isfinite(t))
        or not np.all(np.isfinite(dt)) or np.any(dt <= 0)
        or not np.isfinite(expiry) or expiry < 0
        or np.any(np.diff(np.r_[expiry,t]) <= 0)
        or not np.isfinite(strike) or strike < 0):
        raise ValueError("Require one factor and valid positive-coupon schedule")
    ps = float(curve.discount(expiry))
    p = np.array([float(curve.discount(x)) for x in t])
    if not np.isfinite(ps) or ps <= 0 or np.any(~np.isfinite(p)) or np.any(p <= 0):
        raise ValueError("Invalid discount factors")
    c = strike*dt
    c[-1] += 1
    a,b = model.amplitudes[0],model.decays[0]
    if a == 0 or expiry == 0:
        v = ps-c@p
        return float(max(v if payer else -v,0))
    # Rescale the common Gaussian coordinate by the largest loading.
    d = t-expiry
    load = d if b == 0 else -np.expm1(-b*d)/b
    scale = abs(a)*np.sqrt(expiry if b == 0 else -np.expm1(-2*b*expiry)/(2*b))
    vol = scale*load
    ratio = load/load[-1]
    def bonds(x):
        return p/ps*np.exp(-vol**2/2-ratio*x)
    def f(x):
        return c@bonds(x)-1
    lo,hi = -1.,1.
    while f(lo)<0:
        lo *= 2
    while f(hi)>0:
        hi *= 2
    strikes = bonds(brentq(f,lo,hi))
    return float(sum(w*zero_coupon_bond_option(model,curve,expiry,m,k,
                     "put" if payer else "call")
                     for w,m,k in zip(c,t,strikes) if w>0))
