import importlib.util
from pathlib import Path
import numpy as np

spec = importlib.util.spec_from_file_location(
    "grid_audit", Path(__file__).resolve().parents[1] / "examples" / "multifactor_grid_convergence.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

def test_grid_audit_reproducible():
    first = module.audit(n_paths=64)
    assert first == module.audit(n_paths=64)
    assert [r["steps"] for r in first] == [8, 16, 32, 64, 128]
    assert all(np.isfinite(r["bias"]) and r["se"] > 0 for r in first)

def test_discounted_bond_martingale_smoke():
    rows = module.audit(n_paths=1024)
    for r in rows:
        assert abs(r["bias"]) < 5*r["se"] + 0.001
