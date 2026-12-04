"""Standalone Gaussian HJM Euler convergence audit (synthetic parameters).
Run: python examples/multifactor_grid_convergence.py
Uses common Brownian increments across nested time grids.
"""
import numpy as np

def audit(n_paths=4096, finest=128, seed=2026):
    a = np.array([0.012, 0.008])
    b = np.array([0.15, 0.65])
    rate, expiry, maturity = 0.03, 1., 5.
    rng = np.random.default_rng(seed)
    dw = rng.normal(size=(n_paths, finest, len(a))) / np.sqrt(finest)
    results = []
    for n in (8, 16, 32, 64, 128):
        if finest % n:
            raise ValueError("finest must be divisible by every grid size")
        dt = expiry / n
        increments = dw.reshape(n_paths, n, finest // n, len(a)).sum(axis=2)
        T = np.linspace(0, maturity, 5*n+1)
        f = np.full((n_paths, len(T)), rate)
        log_discount = np.zeros(n_paths)
        for k in range(n):
            tau = T[k:] - k*dt
            sigma = a[:, None] * np.exp(-b[:, None]*tau)
            integral = a[:, None] * (-np.expm1(-b[:, None]*tau)) / b[:, None]
            drift = (sigma*integral).sum(axis=0)
            log_discount -= f[:, k]*dt
            f[:, k:] += drift*dt + increments[:, k, :] @ sigma
        tail = f[:, n:]
        integral = np.sum(0.5 * (tail[:, 1:] + tail[:, :-1]) * np.diff(T[n:]), axis=1)
        bond = np.exp(-integral)
        discounted = np.exp(log_discount)*bond
        target = np.exp(-rate*maturity)
        se = discounted.std(ddof=1)/np.sqrt(n_paths)
        results.append(dict(steps=n, mean=float(discounted.mean()),
                            bias=float(discounted.mean()-target),
                            se=float(se), target=float(target)))
    return results

if __name__ == "__main__":
    for row in audit():
        print(row)
