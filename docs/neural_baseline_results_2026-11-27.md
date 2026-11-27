# Neural benchmark — 27 November 2026

CPU PyTorch 2.10.0, one thread, seed 2026, Adam 0.003, batch 512. Baseline reproduced from examples/neural_bond_option_baseline.py. Experimental variant uses forward * sigmoid(net(x)), 3000 steps instead of 500, and loss MSE(price) + 0.1 MSE(input gradients), with detached analytical targets. Both use synthetic normalized bond calls.

| Model | Domain | N | MAE | RMSE | Delta MAE | Delta violations |
|---|---|---:|---:|---:|---:|---:|
| Baseline | In | 4096 | .01767695 | .02092128 | .21094906 | 0 |
| Baseline | Stress | 2063 | .02763572 | .03112324 | .03286161 | 0 |
| Differential | In | 4096 | .00051921 | .00091403 | .00611628 | 142 |
| Differential | Stress | 2065 | .00147858 | .00256972 | .01474925 | 109 |

Evaluation sets are not identical because training consumes different numbers of random draws. This is exploratory, not a controlled ablation. Differential training improves observed errors but loses intrinsic-bound guarantees and introduces delta violations; do not promote it to production. Next: common held-out seeds, structurally convex pricing architecture, multi-seed evaluation and independent CI. Neither model is a PINN or a calibrated market pricer.
