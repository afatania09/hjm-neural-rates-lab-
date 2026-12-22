import unittest
import numpy as np
from hjm_neural_rates_lab.curve_risk import interpolated_key_rate_pv01,nodewise_pv01

class InterpolatedCurveTests(unittest.TestCase):
    def test_independent_bumps_and_parallel_reconciliation(self):
        t=np.array([0.,1.,3.,7.])
        z=np.array([.01,-.005,.03,.04])
        u=np.array([0.,.5,2.,2.,5.,7.])
        c=np.array([2.,4.,-5.,10.,1.,100.])
        pv,risk=interpolated_key_rate_pv01(t,z,u,c)
        def value(rates):
            return np.dot(c,np.exp(-u*np.interp(u,t,rates)))
        self.assertAlmostEqual(pv,value(z),places=11)
        bump=1e-6
        expected=[]
        for i in range(len(t)):
            shift=np.zeros(len(t))
            shift[i]=bump
            expected.append(1e-4*(value(z+shift)-value(z-shift))/(2*bump))
        np.testing.assert_allclose(risk,expected,rtol=1e-7,atol=1e-9)
        self.assertAlmostEqual(float(risk.sum()),1e-4*(value(z+bump)-value(z-bump))/(2*bump),places=8)

    def test_exact_nodes_match_existing_analytic(self):
        t=[0.,2.,5.]
        z=[0.,.02,.03]
        c=[0.,5.,105.]
        pv,bucket=interpolated_key_rate_pv01(t,z,t,c)
        reference,risk=nodewise_pv01(t,z,c)
        self.assertEqual(pv,reference)
        np.testing.assert_allclose(bucket,risk)

    def test_invalid_grid_and_extrapolation(self):
        for grid,rate,times,flows in [
            ([0,2],[.01,.02],[3],[1]),
            ([0,0],[.01,.02],[0],[1]),
            ([0,1],[.01,.02],[-1],[1]),
            ([0,2],[.01,.02],[1],[float("nan")])
        ]:
            with self.assertRaises(ValueError):
                interpolated_key_rate_pv01(grid,rate,times,flows)
