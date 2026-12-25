"""Muon: momentum, then make the update matrix "orthogonal".

For a weight matrix, plain momentum SGD steps mostly along a few dominant
directions. Muon replaces the update G = U S V^T by U V^T (all singular values
set to 1), so every direction moves by the same amount. U V^T is approximated
with five Newton-Schulz iterations, which only need matrix products and run
well in half precision.

Reference: Keller Jordan et al., https://kellerjordan.github.io/posts/muon/ .
Only used for the 2-D weights inside the blocks; embeddings and the output
layer stay on AdamW.
"""

import torch


@torch.no_grad()
def orthogonalize(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315  # coefficients tuned to push singular values towards 1 fast
    X = G.float()
    transpose = X.size(0) > X.size(1)
    if transpose:
        X = X.T
    X = X / (X.norm() + 1e-7)  # singular values now <= 1
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transpose:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, nesterov: bool = True):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "buf" not in state:
                    state["buf"] = torch.zeros_like(g)
                buf = state["buf"]
                buf.lerp_(g, 1 - group["momentum"])
                g = g.lerp(buf, group["momentum"]) if group["nesterov"] else buf
                u = orthogonalize(g)
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5  # tall matrices get a larger step
                p.add_(u.to(p.dtype), alpha=-group["lr"] * scale)
