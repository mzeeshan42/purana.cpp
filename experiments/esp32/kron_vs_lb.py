"""
kron_vs_lb.py - "train with the structure from the start": LittleBit-style sign layers vs Kronecker sign layers,
both trained FROM SCRATCH at the same bits per weight on the tiny TinyStories byte model.

  lb   : W = diag(h) [ sum_k l_k  sign(u_k) sign(v_k)^T ] diag(g)        (LittleBit, one path: r rank-1 terms)
  kron : W = diag(h) [ sum_k l_k  sign(A_k) (x) sign(B_k) ] diag(g)       (K Kronecker terms, A_k m1 x n1, B_k m2 x n2)

LittleBit is the special case of the Kronecker form with A_k = dout x 1 and B_k = 1 x din. With square-ish factors
each term costs about the same bits (16x16 + 12x12 = 400 vs 192 + 192 = 384) but can be full rank.
The number of terms is set from the same bits-per-weight budget. Same model, data, steps, lr; sign gradient = STE.

  python tiny/kron_vs_lb.py --kind lb   --bpw 2.0 --steps 3000
  python tiny/kron_vs_lb.py --kind kron --bpw 2.0 --steps 3000
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import lb_core as lb
from train_tiny import TinyOPT, load_data, batches, evaluate, sample

sgn = lambda t: lb.STESign.apply(t, None)


def split(n):
    a = max(d for d in range(1, int(math.isqrt(n)) + 1) if n % d == 0)
    return n // a, a                                   # 192 -> (16, 12), 768 -> (32, 24)


class LBScratch(nn.Module):
    def __init__(self, din, dout, bpw):
        super().__init__()
        r = max(8, int((bpw * dout * din - 16 * (dout + din)) / ((dout + din) + 16)))
        self.U, self.V = nn.Parameter(torch.randn(dout, r)), nn.Parameter(torch.randn(din, r))
        self.h, self.g = nn.Parameter(torch.ones(dout)), nn.Parameter(torch.ones(din))
        self.l = nn.Parameter(torch.full((r,), 1.0 / math.sqrt(r * din)))
        self.bias = nn.Parameter(torch.zeros(dout))
        self.terms, self.bits, self.params = r, r * (dout + din) + 16 * (dout + din + r), dout * din
        self.shape = f"{r} rank-1 terms"

    def forward(self, x):
        W = (self.h[:, None] * sgn(self.U) * self.l) @ (sgn(self.V) * self.g[:, None]).T
        return F.linear(x, W, self.bias)


class KronScratch(nn.Module):
    def __init__(self, din, dout, bpw):
        super().__init__()
        (m1, m2), (n1, n2) = split(dout), split(din)
        K = max(1, int((bpw * dout * din - 16 * (dout + din)) / (m1 * n1 + m2 * n2 + 16)))
        self.A, self.B = nn.Parameter(torch.randn(K, m1, n1)), nn.Parameter(torch.randn(K, m2, n2))
        self.h, self.g = nn.Parameter(torch.ones(dout)), nn.Parameter(torch.ones(din))
        self.l = nn.Parameter(torch.full((K,), 1.0 / math.sqrt(K * din)))
        self.bias = nn.Parameter(torch.zeros(dout))
        self.dout, self.din = dout, din
        self.terms, self.bits, self.params = K, K * (m1 * n1 + m2 * n2) + 16 * (dout + din + K), dout * din
        self.shape = f"{K} terms of ({m1}x{n1}) (x) ({m2}x{n2})"

    def forward(self, x):
        # (A (x) B)[i1*m2+i2, j1*n2+j2] = A[i1,j1] * B[i2,j2]
        core = torch.einsum("k,kij,kml->imjl", self.l, sgn(self.A), sgn(self.B)).reshape(self.dout, self.din)
        return F.linear(x, self.h[:, None] * core * self.g[None, :], self.bias)


def build(kind, bpw):
    m = TinyOPT()
    Mod = LBScratch if kind == "lb" else KronScratch
    for b in m.blocks:
        for n in ("q", "k", "v", "o", "fc1", "fc2"):
            L = getattr(b, n)
            setattr(b, n, Mod(L.in_features, L.out_features, bpw))
    mods = [x for x in m.modules() if isinstance(x, (LBScratch, KronScratch))]
    return m, sum(x.bits for x in mods) / sum(x.params for x in mods), mods


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["lb", "kron"], required=True)
    ap.add_argument("--bpw", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--data", default=os.path.join(os.path.dirname(HERE), "data", "tinystories", "TinyStoriesV2-GPT4-valid.txt"))
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(0)
    train, val = load_data(a.data)
    model, real_bpw, mods = build(a.kind, a.bpw)
    T = model.cfg["ctx"]
    print(f"{a.kind}: real {real_bpw:.4f} bits/weight | q: {mods[0].shape} | fc1: {mods[4].shape} | fc2: {mods[5].shape}", flush=True)
    print(f"from scratch, init val {evaluate(model, val, T):.4f} bits/byte", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lb.cosine_with_warmup(s, a.steps, 0.03))
    it = batches(train, a.batch, T, np.random.default_rng(0))
    t0, run, hist = time.time(), 0.0, []
    for step in range(1, a.steps + 1):
        x, y = next(it)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 100 == 0 or step == a.steps:
            el = time.time() - t0
            msg = f"step {step:5d}/{a.steps} | loss {run:.4f} | {el / step:.2f}s/step | ETA {el / step * (a.steps - step) / 60:.1f} min"
            if step % 500 == 0 or step == a.steps:
                v = evaluate(model, val, T); hist.append((step, v)); msg += f" | val {v:.4f} bits/byte"
            print(msg, flush=True)
    out = {"kind": a.kind, "bpw_target": a.bpw, "bpw_real": real_bpw, "val_history": hist, "final_val": hist[-1][1],
           "shapes": [m.shape for m in mods[:6]], "sample": sample(model)}
    json.dump(out, open(os.path.join(HERE, f"kron_vs_lb_{a.kind}_{a.bpw}.json"), "w"), indent=1)
    print(f"final val {hist[-1][1]:.4f} bits/byte\nsample:\n{out['sample']}", flush=True)


if __name__ == "__main__":
    main()
