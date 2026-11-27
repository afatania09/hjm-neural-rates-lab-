"""Positive mixture of mean-one lognormal laws: static strike arbitrage constraints.
Run from examples with PyTorch installed. Synthetic normalized calls only.
"""
import torch
from torch import nn
from neural_bond_option_baseline import reference, sample

class ConvexSurrogate(nn.Module):
    def __init__(self, components=8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1,32), nn.SiLU(), nn.Linear(32,2*components))
    def forward(self,x):
        m,s=x.unbind(-1)
        logits, scales=self.net(s.unsqueeze(-1)).chunk(2,dim=-1)
        weights=logits.softmax(-1)
        vol=s.unsqueeze(-1)*(0.25+1.5*scales.sigmoid())
        inputs=torch.stack((m.unsqueeze(-1).expand_as(vol),vol),dim=-1)
        return (weights*reference(inputs)).sum(-1)

def evaluate(model, seed=991, stress=False):
    x=sample(8192,torch.Generator().manual_seed(seed),stress)
    if stress:
        x=x[x[:,0].abs()>0.3]
    x.requires_grad_()
    p=model(x)
    y=reference(x)
    dp=torch.autograd.grad(p.sum(),x,create_graph=True)[0][:,0]/x[:,0].exp()
    dy=torch.autograd.grad(y.sum(),x)[0][:,0]/x[:,0].exp()
    gamma=torch.autograd.grad(dp.sum(),x)[0][:,0]/x[:,0].exp()
    return dict(mae=(p-y).abs().mean().item(),delta_mae=(dp-dy).abs().mean().item(),
                delta_violations=((dp < -1e-6)|(dp > 1+1e-6)).sum().item(),
                gamma_violations=(gamma < -1e-6).sum().item())

def train(seed=2026, steps=1000):
    torch.manual_seed(seed)
    g=torch.Generator().manual_seed(seed)
    model=ConvexSurrogate()
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    for _ in range(steps):
        x=sample(512,g)
        loss=(model(x)-reference(x)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model

if __name__=='__main__':
    torch.set_num_threads(1)
    for seed in (2026,2027,2028):
        model=train(seed)
        print(seed,evaluate(model),evaluate(model,stress=True))
