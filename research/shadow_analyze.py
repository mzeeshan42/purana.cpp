"""
shadow_analyze.py - what did the RL agent learn? Runs the trained policy on held-out tasks and reports how it
nudges shadows, how often weights flip, how it uses the shadow range, and its rule as readable tables.
usage: python research/shadow_analyze.py [research/shadow_rl/agent.pt]
"""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shadow_rl import make_tasks, run_episode, mlp_policy, chain_guess, sgn, evaluate

path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "shadow_rl", "agent.pt")
ck = torch.load(path)
theta = ck["theta"]
pol = mlp_policy(theta[None])
Y = make_tasks(256, seed=999)
final, late, (log, S1, S2) = run_episode(pol, Y, 1, seed=123, record=True)
out = []
p = out.append
p(f"agent on 256 held-out tasks: final acc {final.mean() * 100:.1f}% | solved exactly {(final == 1).float().mean() * 100:.1f}%")
for n, r in ck["baselines"].items():
    p(f"   baseline {n:30s}: final acc {r['final_acc'] * 100:5.1f}% | solved {r['solved'] * 100:5.1f}%")

F = torch.stack([f for f, d, a, b in log])            # (T, N, 30, NF)
Dl = torch.stack([d for f, d, a, b in log])           # (T, N, 30)
Ws = torch.stack([torch.cat([sgn(a).reshape(a.shape[0], 20), sgn(b).reshape(b.shape[0], 10)], 1) for f, d, a, b in log])
T, N = Dl.shape[:2]
hid, outl = slice(0, 20), slice(20, 30)

p("\n--- how often it acts ---")
err_any = (F[..., 7].abs().amax(2) > 0)                # this row had any output error (same for all weights)
for name, sl in [("hidden", hid), ("output", outl)]:
    d = Dl[..., sl]
    p(f"{name:6s}: nudges on {(d != 0).float().mean() * 100:5.1f}% of (weight, step) | "
      f"on rows with an error {(d[err_any] != 0).float().mean() * 100:5.1f}% | on correct rows {(d[~err_any] != 0).float().mean() * 100:5.1f}% | "
      f"mean |nudge| {d.abs().mean():.2f}")

p("\n--- flips (weight sign changes) per weight per episode ---")
flips = (Ws[1:] != Ws[:-1]).float().sum(0)            # (N, 30)
p(f"hidden: {flips[:, hid].mean():.2f}   output: {flips[:, outl].mean():.2f}   (episode = {T} steps)")
early, lateh = (Ws[1:T // 2] != Ws[:T // 2 - 1]).float().sum(0), (Ws[T // 2 + 1:] != Ws[T // 2:-1]).float().sum(0)
p(f"first half of training: {early.mean():.2f} flips/weight | second half: {lateh.mean():.2f}  (settling down?)")

p("\n--- how it uses the int4 shadow (end of episode) ---")
for name, S in [("hidden", S1.reshape(N, 20)), ("output", S2.reshape(N, 10))]:
    hist = torch.bincount((S.flatten() + 8).long(), minlength=16)
    pct = (hist.float() / hist.sum() * 100).tolist()
    p(f"{name:6s}: " + " ".join(f"{v - 8:+d}:{x:4.1f}%" for v, x in zip(range(16), pct)))
    p(f"        saturated at -8 or +7: {((S == -8) | (S == 7)).float().mean() * 100:.1f}% | within 1 of the flip point: {((S == 0) | (S == -1)).float().mean() * 100:.1f}%")

p("\n--- its rule, output layer: mean nudge by (error, input bit x, weight w) ---")
p("error = (target - output)/2 ; '+' = shadow pushed up (toward w = +1)")
fo, do = F[..., outl, :], Dl[..., outl]
for e in (-1, 0, 1):
    for x in (-1, 1):
        for w in (-1, 1):
            m = (fo[..., 7] == e) & (fo[..., 1] == x) & (fo[..., 2] == w)
            if m.sum() > 50:
                p(f"   error {e:+d}  x {x:+d}  w {w:+d} : mean nudge {do[m].mean():+5.2f}   (n={int(m.sum())})")

p("\n--- its rule, hidden layer: mean nudge by (blame = sum_k error_k * w_kj, input x, near threshold) ---")
fh, dh = F[..., hid, :], Dl[..., hid]
blame = fh[..., 8] * fh[..., 9] + fh[..., 11] * fh[..., 12]
near = fh[..., 4].abs() <= 0.21
for b in (-2, -1, 0, 1, 2):
    for x in (-1, 1):
        for nr in (True, False):
            m = (blame == b) & (fh[..., 1] == x) & (near == nr)
            if m.sum() > 50:
                p(f"   blame {b:+d}  x {x:+d}  {'near thr' if nr else 'far     '} : mean nudge {dh[m].mean():+5.2f}   (n={int(m.sum())})")

p("\n--- does it look like the hand-written chain rule? ---")
g = chain_guess(F.reshape(-1, 30, F.shape[-1])).reshape(Dl.shape)
for name, sl in [("hidden", hid), ("output", outl)]:
    a, b = Dl[..., sl].flatten(), g[..., sl].flatten()
    nz = b != 0
    agree = (torch.sign(a[nz]) == torch.sign(b[nz])).float().mean() * 100 if nz.any() else float("nan")
    corr = torch.corrcoef(torch.stack([a, b]))[0, 1]
    p(f"{name:6s}: correlation with chain guess {corr:+.2f} | where the guess acts, same direction {agree:.1f}%")

txt = "\n".join(out)
print(txt)
open(os.path.join(os.path.dirname(path), "analysis.txt"), "w").write(txt)
