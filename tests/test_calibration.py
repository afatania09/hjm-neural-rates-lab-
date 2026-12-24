"""Synthetic parameter recovery and identification diagnostics."""
import unittest

import numpy as np

from hjm_rates import FlatForwardCurve, GaussianHJM
from hjm_rates.calibration import SwaptionQuote, calibrate_one_factor
from hjm_rates.swaption_benchmark import jamshidian_swaption


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.curve = FlatForwardCurve(0.03)
        self.truth = GaussianHJM((0.017,), (0.21,))

    def quote(self, expiry, tenor, payer=True):
        t = tuple(expiry + j for j in range(1, tenor + 1))
        d = (1.,) * tenor
        price = jamshidian_swaption(self.truth, self.curve, expiry, t, d, 0.03, payer)
        return SwaptionQuote(expiry, t, d, 0.03, price, payer, 1e-4)

    def test_recovery_and_holdout(self):
        quotes = [self.quote(1, 2), self.quote(2, 5), self.quote(5, 3, False)]
        fit = calibrate_one_factor(self.curve, quotes, initial=(0.008, 0.5))
        self.assertTrue(fit.converged)
        self.assertEqual(fit.jacobian_rank, 2)
        np.testing.assert_allclose(fit.model.amplitudes, self.truth.amplitudes, atol=1e-8)
        np.testing.assert_allclose(fit.model.decays, self.truth.decays, atol=1e-7)
        q = self.quote(3, 7)
        holdout = jamshidian_swaption(fit.model, self.curve, q.expiry,
                                     q.payment_times, q.accruals, q.strike)
        self.assertAlmostEqual(holdout, q.premium, places=8)

    def test_repeated_quote_not_identified(self):
        q = self.quote(2, 5)
        fit = calibrate_one_factor(self.curve, [q, q])
        self.assertEqual(fit.jacobian_rank, 1)
        self.assertTrue(np.isinf(fit.jacobian_condition))

    def test_invalid_quotes(self):
        with self.assertRaises(ValueError):
            calibrate_one_factor(self.curve, [self.quote(1, 2)])
        with self.assertRaises(ValueError):
            calibrate_one_factor(self.curve, [self.quote(1, 2)] * 2, initial=(-1, 0.1))


if __name__ == "__main__":
    unittest.main()
