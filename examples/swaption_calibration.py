"""Recover one-factor parameters from synthetic premiums and price a holdout."""
from hjm_rates import FlatForwardCurve, GaussianHJM
from hjm_rates.calibration import SwaptionQuote, calibrate_one_factor
from hjm_rates.swaption_benchmark import jamshidian_swaption


def main():
    curve = FlatForwardCurve(.03)
    truth = GaussianHJM((.017,), (.21,))

    def quote(expiry, tenor):
        times = tuple(expiry + j for j in range(1, tenor + 1))
        accruals = (1.,) * tenor
        premium = jamshidian_swaption(truth, curve, expiry, times, accruals, .03)
        return SwaptionQuote(expiry, times, accruals, .03, premium, scale=1e-4)

    fit = calibrate_one_factor(curve, [quote(1, 2), quote(2, 5), quote(5, 3)])
    holdout = quote(3, 7)
    predicted = jamshidian_swaption(fit.model, curve, holdout.expiry,
                                    holdout.payment_times, holdout.accruals, holdout.strike)
    print(fit)
    print(f"Holdout premium: {predicted:.10f}; synthetic target: {holdout.premium:.10f}")


if __name__ == "__main__":
    main()
