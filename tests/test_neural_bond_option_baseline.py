import importlib.util
from pathlib import Path
import pytest

torch = pytest.importorskip("torch")
spec = importlib.util.spec_from_file_location("neural_baseline", Path(__file__).resolve().parents[1] / "examples" / "neural_bond_option_baseline.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def test_reference_at_money():
    x = torch.tensor([[0., 0.2]], dtype=torch.float64)
    expected = 0.079655674554
    assert abs(m.reference(x).item()-expected) < 1e-10

def test_neural_bounds_and_gradients():
    x = m.sample(1024, torch.Generator().manual_seed(17), True)
    x.requires_grad_()
    model = m.Surrogate()
    price = model(x)
    forward = torch.exp(x[:,0])
    assert torch.all(price >= torch.relu(forward-1))
    assert torch.all(price <= forward)
    assert torch.isfinite(torch.autograd.grad(price.sum(), x)[0]).all()
