import pytest
from hjm_rates import FlatForwardCurve, GaussianHJM
from hjm_rates.swaptions import european_swaption_mc
from hjm_rates.swaption_benchmark import jamshidian_swaption

@pytest.mark.parametrize("decay",[0.,0.2])
@pytest.mark.parametrize("payer",[True,False])
def test_benchmark_mc(decay,payer):
    m=GaussianHJM((0.015,),(decay,))
    c=FlatForwardCurve(0.03)
    args=(m,c,2,[3,4,5,6],[1]*4,0.03)
    exact=jamshidian_swaption(*args,payer=payer)
    mc=european_swaption_mc(*args,payer=payer,n_paths=80000)
    assert abs(exact-mc.price)<5*mc.standard_error

def test_parity():
    m=GaussianHJM((0.015,),(0.2,))
    c=FlatForwardCurve(0.03)
    t=[3,4,5]
    args=(m,c,2,t,[1]*3,0.04)
    assert jamshidian_swaption(*args)-jamshidian_swaption(*args,payer=False)==pytest.approx(c.discount(2)-c.discount(5)-0.04*sum(c.discount(x) for x in t),abs=1e-11)
