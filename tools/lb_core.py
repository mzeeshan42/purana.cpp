"""
lb_core.py - LittleBit building blocks, written to follow the paper (arXiv 2506.13771v5).

Equation / section references are to that paper.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ bits per weight (Appendix D)
def bpw(dout, din, r, residual=True):
    """Eq. (16): average bits per weight of one LittleBit layer (1-bit signs + FP16 h, g, l)."""
    paths = 2 if residual else 1
    return paths * (r * (dout + din) + 16 * (dout + din + r)) / (dout * din)


def rank_for(dout, din, b, residual=True):
    """Eq. (17), rounded to the nearest integer (App. D: 'round ... to the nearest suitable integer')."""
    if residual:
        r = (b * dout * din - 32 * (dout + din)) / (2 * (dout + din) + 32)
    else:
        r = (b * dout * din - 16 * (dout + din)) / ((dout + din) + 16)
    return max(1, int(round(r)))


# ------------------------------------------------------------------ sign functions (Sec. 4.1, App. B.2)
class SmoothSign(torch.autograd.Function):
    """forward: sign(x) (0 -> +1);  backward: d/dx tanh(k x) = k (1 - tanh^2(k x)), k = 100."""
    @staticmethod
    def forward(ctx, x, k):
        ctx.save_for_backward(x); ctx.k = k
        return torch.where(x >= 0, 1.0, -1.0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        t = torch.tanh(ctx.k * x)
        return g * ctx.k * (1 - t * t), None


class STESign(torch.autograd.Function):
    """forward: sign(x); backward: identity (straight-through estimator), the paper's ablation baseline."""
    @staticmethod
    def forward(ctx, x, k=None):
        return torch.where(x >= 0, 1.0, -1.0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        return g, None


# ------------------------------------------------------------------ Dual-SVID (Sec. 3.2)
def dual_svid(W, r):
    """W (dout x din) -> latent U' (dout x r), V' (din x r) and scales h0, g0, l0.

    Truncated SVD W ~ U' V'^T; singular values are split evenly (sqrt) between U' and V'
    (the paper does not specify the split). |U'| ~ h0 lu^T and |V'| ~ g0 lv^T by rank-1 SVD,
    l0 = lu * lv (Eq. 6-8). Latent U, V are initialised to U', V'.
    """
    U, S, Vh = torch.linalg.svd(W.float(), full_matrices=False)
    s = S[:r].sqrt()
    Up, Vp = U[:, :r] * s, Vh[:r].T * s

    def rank1(M):
        u, sv, vh = torch.linalg.svd(M.abs(), full_matrices=False)
        a, b = u[:, 0] * sv[0].sqrt(), vh[0] * sv[0].sqrt()
        return (-a, -b) if a.sum() < 0 else (a, b)    # Perron vector: make both non-negative

    h, lu = rank1(Up)
    g, lv = rank1(Vp)
    return Up, Vp, h, g, lu * lv


# ------------------------------------------------------------------ the layer (Sec. 3.1, 3.3)
class LittleBitLinear(nn.Module):
    """Replaces nn.Linear. W_hat = sum over paths of diag(h) sign(U) diag(l) sign(V)^T diag(g) (Eq. 4, 9, 10)."""

    def __init__(self, lin: nn.Linear, b: float, residual=True, sign="smooth", k=100.0):
        super().__init__()
        W = lin.weight.data.float()
        self.dout, self.din = W.shape
        self.residual, self.k = residual, k
        self.sign_fn = SmoothSign if sign == "smooth" else STESign
        self.r = rank_for(self.dout, self.din, b, residual)
        self.paths = nn.ModuleList()
        target = W
        for _ in range(2 if residual else 1):
            U, V, h, g, l = dual_svid(target, self.r)
            p = nn.Module()
            p.U, p.V, p.h, p.g, p.l = (nn.Parameter(t.clone()) for t in (U, V, h, g, l))
            self.paths.append(p)
            with torch.no_grad():
                target = target - self.path_weight(p)          # residual path starts from W - W_pri,0
        self.bias = nn.Parameter(lin.bias.data.clone()) if lin.bias is not None else None

    def sgn(self, x):
        return self.sign_fn.apply(x, self.k)

    def path_weight(self, p):
        return (p.h[:, None] * self.sgn(p.U) * p.l) @ (self.sgn(p.V) * p.g[:, None]).T

    def forward(self, x):
        # Same result as Eq. (5); for these tiny layers building W_hat once per call is cheaper.
        W = sum(self.path_weight(p) for p in self.paths)
        return F.linear(x, W, self.bias)

    def bits(self):
        return bpw(self.dout, self.din, self.r, self.residual) * self.dout * self.din


def convert(model, b, residual=True, sign="smooth", k=100.0, kv_factor=1.0):
    """Swap every nn.Linear inside the transformer blocks for a LittleBitLinear. Returns real BPW."""
    bits = n = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}"
            if isinstance(child, nn.Linear) and ".layers." in full:
                lb = LittleBitLinear(child, b, residual, sign, k)
                setattr(mod, cname, lb)
                bits += lb.bits(); n += lb.dout * lb.din
    return bits / n


# ------------------------------------------------------------------ QAT loss (Eq. 11)
def qat_loss(s_out, t_out, lam=10.0, official=True):
    """L = L_out + lambda * L_inter (Eq. 11).

    official=True matches SamsungLabs/LittleBit utils/kd_utils.py:
      L_out   = KL(teacher || student) with reduction 'batchmean' on (B, T, V) logits
                -> summed over all tokens of a sequence, divided only by the batch size B
      L_inter = SUM over blocks of per-element MSE of hidden_states[1:]
    official=False is the per-token / mean-over-layers variant used in our first Phase 0 runs, which
    makes L_inter ~30x larger than L_out on Pythia-14M (the official weighting makes L_out dominate).
    """
    sl, tl = s_out.logits, t_out.logits
    B, T = sl.shape[0], sl.shape[1]
    kl_sum = F.kl_div(F.log_softmax(sl, -1).flatten(0, 1), F.log_softmax(tl, -1).flatten(0, 1),
                      log_target=True, reduction="sum")
    l_out = kl_sum / B if official else kl_sum / (B * T)
    if lam == 0:
        return l_out, l_out.detach(), torch.zeros(())
    # hidden_states[0] is the embedding output (identical for both) -> skip it
    mses = torch.stack([F.mse_loss(s, t) for s, t in zip(s_out.hidden_states[1:], t_out.hidden_states[1:])])
    l_inter = mses.sum() if official else mses.mean()
    return l_out + lam * l_inter, l_out.detach(), l_inter.detach()


def cosine_with_warmup(step, total, warmup_frac=0.02):
    w = max(1, int(total * warmup_frac))
    if step < w:
        return (step + 1) / w
    return 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w)))
