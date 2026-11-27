import sys
from pathlib import Path
import pytest
torch=pytest.importorskip("torch")
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"examples"))
from convex_neural_bond_option import ConvexSurrogate

@pytest.mark.parametrize("seed",[17,2026,2027])
def test_structural_constraints(seed):
    torch.manual_seed(seed)
    model=ConvexSurrogate().double()
    m,s=torch.meshgrid(torch.linspace(-1,1,101,dtype=torch.float64),
                       torch.linspace(.01,.8,31,dtype=torch.float64),indexing="ij")
    x=torch.stack((m.flatten(),s.flatten()),-1).requires_grad_()
    p=model(x)
    f=x[:,0].exp()
    delta=torch.autograd.grad(p.sum(),x,create_graph=True)[0][:,0]/f
    gamma=torch.autograd.grad(delta.sum(),x)[0][:,0]/f
    assert (p>=torch.relu(f-1)-1e-10).all()
    assert (p<=f+1e-10).all()
    assert (delta>=-1e-9).all() and (delta<=1+1e-9).all()
    assert (gamma>=-1e-9).all()
