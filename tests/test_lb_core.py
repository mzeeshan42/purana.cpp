"""
Checks lb_core.py against numbers printed in the paper (arXiv 2506.13771v5) and against basic math.
run: python test_lb_core.py
"""
import torch
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
import lb_core as lb

ok = True
def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")

# --- Appendix D, Example 1: 4096x4096 at b=0.55 -> r = 546, b = 0.5498
r = lb.rank_for(4096, 4096, 0.55); b = lb.bpw(4096, 4096, r)
check("App. D example 1 rank", r == 546, f"(r={r})")
check("App. D example 1 bpw", abs(b - 0.5498) < 1e-4, f"(b={b:.5f}; paper prints 0.5498, truncated)")

# --- Appendix D, Example 2: 4096x11008 at b=0.1 -> r = 133, b = 0.0999
r = lb.rank_for(4096, 11008, 0.1); b = lb.bpw(4096, 11008, r)
check("App. D example 2 rank", r == 133, f"(r={r})")
check("App. D example 2 bpw", abs(b - 0.0999) < 5e-5, f"(b={b:.4f})")

# --- App. H.1: Llama2-7B MLP (11008 -> 4096) at 0.3 BPW uses r = 431
r = lb.rank_for(4096, 11008, 0.3)
check("App. H.1 rank at 0.3 BPW", r == 431, f"(r={r})")

# --- Table 13: kernel ranks are 2 paths x r, rounded up to a multiple of 64
for (dout, din, b, r_tab) in [(4096, 11008, 0.1, 320), (4096, 11008, 0.3, 896), (4096, 11008, 0.55, 1664),
                              (8192, 28672, 0.1, 640)]:
    r = lb.rank_for(dout, din, b); r2 = -(-2 * r // 64) * 64
    check(f"Table 13 rank {dout}x{din} @ {b}", r2 == r_tab, f"(2*{r}={2 * r} -> {r2}, paper {r_tab})")
# OPEN QUESTION (not a test): Table 13's Llama2-70B ATTN-like rows (8192x8192) list 416 / 1248, while
# 2r rounded to 64 gives 384 / 1216. Llama2-70B uses GQA, so those kernel rows were likely sized differently.
for b, r_tab in [(0.1, 416), (0.3, 1248)]:
    r = lb.rank_for(8192, 8192, b)
    print(f"[INFO] Table 13 ATTN 8192x8192 @ {b}: formula 2r={2 * r} -> {-(-2 * r // 64) * 64}, paper lists {r_tab}")

# --- Proposition 1 / Eq. (5): factorised forward equals X W_hat^T
torch.manual_seed(0)
lin = torch.nn.Linear(96, 64)
L = lb.LittleBitLinear(lin, b=4.0)
x = torch.randn(5, 96)
p = L.paths[0]
y5 = ((((x * p.g) @ L.sgn(p.V)) * p.l) @ L.sgn(p.U).T) * p.h
y4 = x @ L.path_weight(p).T
check("Eq. (5) == Eq. (4)", torch.allclose(y5, y4, atol=1e-5), f"(max diff {(y5 - y4).abs().max():.1e})")

# --- Dual-SVID: scales non-negative; the multi-scale init beats plain sign(U)sign(V)^T with one best scalar
# (W with real low-rank structure plus noise, like LLM weights)
torch.manual_seed(0)
W = torch.randn(64, 8) @ torch.randn(8, 96) * torch.rand(64, 1) * torch.rand(1, 96) + 0.05 * torch.randn(64, 96)
U, V, h, g, l = lb.dual_svid(W, 8)
check("Dual-SVID scales non-negative", (h >= -1e-6).all() and (g >= -1e-6).all() and (l >= -1e-6).all())
dual = (h[:, None] * torch.sign(U) * l) @ (torch.sign(V) * g[:, None]).T
plain = torch.sign(U) @ torch.sign(V).T
alpha = (plain * W).sum() / (plain * plain).sum()
e_dual = ((dual - W).norm() / W.norm()).item(); e_plain = ((alpha * plain - W).norm() / W.norm()).item()
check("Dual-SVID beats single-scale binarisation", e_dual < e_plain, f"({e_dual:.3f} vs {e_plain:.3f})")

# --- Residual path starts from W - W_pri,0 and makes the init better at the same bit budget
torch.manual_seed(0)
lin = torch.nn.Linear(96, 64)
Lr = lb.LittleBitLinear(lin, b=6.0, residual=True); Ln = lb.LittleBitLinear(lin, b=6.0, residual=False)
with torch.no_grad():
    er = (sum(Lr.path_weight(p) for p in Lr.paths) - lin.weight).norm() / lin.weight.norm()
    en = (Ln.path_weight(Ln.paths[0]) - lin.weight).norm() / lin.weight.norm()
check("residual init closer to W than single path (same bits)", er < en, f"({er:.3f} vs {en:.3f})")

# --- SmoothSign gradient = k (1 - tanh^2(kx)), k = 100
x = torch.tensor([0.0, 0.005, -0.02, 0.3], requires_grad=True)
lb.SmoothSign.apply(x, 100.0).sum().backward()
want = 100 * (1 - torch.tanh(100 * x.detach()) ** 2)
check("SmoothSign forward/backward", torch.allclose(x.grad, want), f"(grad {x.grad.tolist()})")

print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
