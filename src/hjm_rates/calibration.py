"""Bounded one-factor HJM calibration to single-curve swaption premiums."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .gaussian_hjm import GaussianHJM
from .swaption_benchmark import jamshidian_swaption


@dataclass(frozen=True)
class SwaptionQuote:
    expiry: float
    payment_times: tuple[float, ...]
    accruals: tuple[float, ...]
    strike: float
    premium: float
    payer: bool = True
    scale: float = 1.0  # premium error scale, e.g. bid/ask half-width


@dataclass(frozen=True)
class CalibrationResult:
    model: GaussianHJM
    fitted_premiums: tuple[float, ...]
    residuals: tuple[float, ...]
    weighted_rmse: float
    jacobian_rank: int
    jacobian_condition: float
    active_bounds: tuple[int, ...]
    converged: bool
    evaluations: int


def calibrate_one_factor(curve, quotes, initial=(0.01, 0.15),
                         bounds=((1e-5, 0.0), (0.10, 2.0))):
    """Fit positive amplitude and nonnegative decay by weighted least squares.

    Prices are per unit notional; no implied-vol convention is assumed. A
    successful optimizer is not evidence of identification: inspect rank,
    condition, bound flags and holdout pricing residuals separately.
    """
    quotes = tuple(quotes)
    if len(quotes) < 2:
        raise ValueError("At least two quotes are required")
    target = np.array([q.premium for q in quotes], dtype=float)
    scale = np.array([q.scale for q in quotes], dtype=float)
    if (not np.all(np.isfinite(target)) or np.any(target < 0)
            or not np.all(np.isfinite(scale)) or np.any(scale <= 0)):
        raise ValueError("Premiums must be nonnegative and scales positive")
    low, high = (np.asarray(x, dtype=float) for x in bounds)
    x0 = np.asarray(initial, dtype=float)
    if (low.shape != (2,) or high.shape != (2,) or x0.shape != (2,)
            or not all(np.all(np.isfinite(x)) for x in (low, high, x0))
            or low[0] <= 0 or low[1] < 0 or np.any(low >= high)
            or np.any(x0 < low) or np.any(x0 > high)):
        raise ValueError("Invalid parameter bounds or initial guess")

    def prices(x):
        model = GaussianHJM((float(x[0]),), (float(x[1]),))
        return np.array([
            jamshidian_swaption(model, curve, q.expiry, q.payment_times,
                                q.accruals, q.strike, payer=q.payer)
            for q in quotes
        ])

    fit = least_squares(lambda x: (prices(x) - target) / scale, x0,
                        bounds=(low, high), x_scale="jac",
                        ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=300)
    fitted = prices(fit.x)
    residual = fitted - target
    # Scale parameter columns by the fitted amplitude and unit decay scale.
    # Relative amplitude improves interpretability; rank is numerical only.
    jac = fit.jac * np.array([fit.x[0], 1.0])
    singular = np.linalg.svd(jac, compute_uv=False)
    rank = int(np.linalg.matrix_rank(jac))
    condition = float(singular[0] / singular[-1]) if rank == 2 else float("inf")
    return CalibrationResult(
        GaussianHJM((float(fit.x[0]),), (float(fit.x[1]),)),
        tuple(map(float, fitted)), tuple(map(float, residual)),
        float(np.sqrt(np.mean((residual / scale)**2))), rank, condition,
        tuple(map(int, fit.active_mask)), bool(fit.success), int(fit.nfev),
    )
