"""Neural surrogate for normalized Gaussian HJM bond calls.
Optional dependency: torch. Run with python examples/neural_bond_option_baseline.py.
Synthetic benchmark, not market calibration or a PINN.
"""
import math
import torch
from torch import nn

def reference(x):
    # x: log forward moneyness, integrated standard deviation
    m, s = x.unbind(-1)
    d1 = m/s + s/2
    d2 = d1-s
    cdf = lambda z: (1+torch.erf(z/math.sqrt(2)))/2
    return torch.exp(m)*cdf(d1)-cdf(d2)

class Surrogate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2,64), nn.SiLU(),
                                 nn.Linear(64,64), nn.SiLU(), nn.Linear(64,1))
    def forward(self,x):
        m = x[...,0]
        forward = torch.exp(m)
        lower = torch.relu(forward-1)
        # Enforce intrinsic and upper price bounds by construction.
        return lower + (forward-lower)*torch.sigmoid(self.net(x).squeeze(-1))

def sample(n, generator, stress=False):
    u = torch.rand(n,2,generator=generator)
    lo, hi = (-0.6,0.6) if stress else (-0.3,0.3)
    return torch.stack((lo+(hi-lo)*u[:,0], 0.01+0.49*u[:,1]),dim=1)

def train(seed=2026, epochs=500):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = Surrogate()
    opt = torch.optim.Adam(model.parameters(),lr=0.003)
    for _ in range(epochs):
        x = sample(512,g)
        loss = (model(x)-reference(x)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    for label, stress in [('in_domain',False),('wide_domain',True)]:
        x = sample(4096,g,stress)
        if stress:
            x = x[x[:,0].abs()>0.3]
        x.requires_grad_()
        pred = model(x)
        truth = reference(x)
        delta = torch.autograd.grad(pred.sum(),x)[0][:,0]/torch.exp(x[:,0])
        exact_delta = torch.autograd.grad(truth.sum(),x)[0][:,0]/torch.exp(x[:,0])
        error = (pred-truth).detach()
        print(dict(domain=label, mae=error.abs().mean().item(),
                   rmse=error.square().mean().sqrt().item(),
                   max_error=error.abs().max().item(),
                   delta_mae=(delta-exact_delta).abs().mean().item(),
                   delta_violations=((delta<0)|(delta>1)).sum().item()))
    return model

if __name__ == '__main__':
    train()
