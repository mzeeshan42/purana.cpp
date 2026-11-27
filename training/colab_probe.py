"""
colab_probe.py - how fast would this GPU train a 1B character-level LittleBit model (0.1 bits per weight)?

Measures, on whatever GPU the runtime has:
  1. raw bf16/fp16 matmul speed, and the skinny matmuls LittleBit uses (rank ~50-80)
  2. real training speed (forward + backward) of ONE layer of the planned 1B char model:
       dense : d 2048, 16 heads, MLP 8192, all linears LittleBit 0.1 bpw, causal flash attention, context 2048
       MoE   : same attention, MLP = 8 experts x 4096 (top-2) -> same compute per token, 3x the stored weights
  3. extrapolates to the full 24-layer model and prints training time for typical data sizes

Runs in ~3-5 minutes. On a CPU it shrinks itself to a toy size (just to test the code).
"""
import math, time, torch, torch.nn as nn, torch.nn.functional as F

def find_device():
    """CUDA GPU, or any other PyTorch accelerator (e.g. Colab's native 'tpu' device), else CPU"""
    if torch.cuda.is_available():
        return "cuda"
    try:
        if torch.accelerator.is_available():
            return torch.accelerator.current_accelerator().type
    except Exception:
        pass
    return "cpu"


import sys
FULL_CPU = "--cpu-full" in sys.argv                                 # full-size model on the CPU (fp32, batch 1)
DENSE_ONLY = "--dense-only" in sys.argv
DEV = find_device()
CUDA, ACC = DEV == "cuda", DEV != "cpu"
DT = torch.float16 if CUDA and not torch.cuda.is_bf16_supported() else torch.bfloat16
if FULL_CPU and not ACC: DT = torch.float32
if CUDA:
    p = torch.cuda.get_device_properties(0)
    NAME, MEMGB = p.name, p.total_memory / 2**30
elif ACC:
    NAME, MEMGB = f"{DEV} accelerator", 0
elif FULL_CPU:
    NAME, MEMGB = f"CPU, {torch.get_num_threads()} threads, full size", 0
else:
    NAME, MEMGB = "CPU (toy size, only tests the code)", 0
print(f"device: {NAME} | memory {MEMGB:.0f} GB | compute dtype {DT} | torch {torch.__version__}")

# full-size config (scaled down on CPU)
D, H, FF, L, T, BPW = (2048, 16, 8192, 24, 2048, 0.1) if ACC or FULL_CPU else (256, 4, 1024, 24, 256, 0.1)
E, FFE, TOPK = 8, FF // 2, 2


def sync():
    if CUDA: torch.cuda.synchronize()
    elif ACC: torch.accelerator.synchronize()


def timeit(fn, warm=3, n=10):
    for _ in range(warm): fn()
    sync(); t = time.time()
    for _ in range(n): fn()
    sync(); return (time.time() - t) / n


# ---- 1. matmul speed
def mm_tflops(m, k, n):
    a, b = torch.randn(m, k, device=DEV, dtype=DT), torch.randn(k, n, device=DEV, dtype=DT)
    return 2 * m * k * n / timeit(lambda: a @ b) / 1e12
S = 8192 if ACC else (2048 if FULL_CPU else 512)
print(f"\nmatmul {S}x{S}x{S}: {mm_tflops(S, S, S):.1f} TFLOPS")
print(f"LittleBit-shaped (tokens 16384 x 2048 -> rank 64): {mm_tflops(16384 if ACC else (2048 if FULL_CPU else 1024), D, 64):.1f} TFLOPS")


# ---- 2. one layer of the 1B char model, LittleBit at 0.1 bpw
class SmoothSign(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x); return torch.where(x >= 0, 1.0, -1.0).to(x.dtype)
    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors; return g * 100 * (1 - torch.tanh(100 * x) ** 2)


class LB(nn.Module):
    """LittleBit linear: 2 paths (main + residual), signs of U, V + scale vectors; rank from the bit budget"""
    def __init__(s, din, dout, bpw=BPW):
        super().__init__()
        s.r = max(8, round(bpw * din * dout / (2 * (din + dout))))
        s.V = nn.Parameter(torch.randn(2, s.r, din) * 0.02); s.U = nn.Parameter(torch.randn(2, dout, s.r) * 0.02)
        s.g = nn.Parameter(torch.ones(2, 1, din)); s.l = nn.Parameter(torch.ones(2, 1, s.r)); s.h = nn.Parameter(torch.ones(2, 1, dout))
        s.bits = 2 * s.r * (din + dout)
    def forward(s, x):
        V, U = SmoothSign.apply(s.V).to(x.dtype), SmoothSign.apply(s.U).to(x.dtype)
        y = 0
        for p in range(2):
            y = y + ((((x * s.g[p]) @ V[p].t()) * s.l[p]) @ U[p].t()) * s.h[p]
        return y


class Block(nn.Module):
    def __init__(s, moe):
        super().__init__()
        s.n1, s.n2 = nn.RMSNorm(D), nn.RMSNorm(D)
        s.qkv, s.o = LB(D, 3 * D), LB(D, D)
        s.moe = moe
        if moe:
            s.router = nn.Linear(D, E, bias=False)
            s.up = nn.ModuleList(LB(D, FFE) for _ in range(E)); s.down = nn.ModuleList(LB(FFE, D) for _ in range(E))
        else:
            s.up, s.down = LB(D, FF), LB(FF, D)
    def mlp(s, x):
        if not s.moe:
            return s.down(F.gelu(s.up(x)))
        xf = x.reshape(-1, D)
        w, idx = torch.topk(torch.softmax(s.router(xf).float(), -1), TOPK, -1)
        w = (w / w.sum(-1, keepdim=True)).to(x.dtype)
        out = torch.zeros_like(xf)
        for e in range(E):                                        # tokens routed to expert e
            tok, slot = torch.nonzero(idx == e, as_tuple=True)
            if tok.numel():
                y = s.down[e](F.gelu(s.up[e](xf[tok])))
                out.index_add_(0, tok, y * w[tok, slot, None])
        return out.view_as(x)
    def forward(s, x):
        B, T_, _ = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T_, 3, H, D // H).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T_, D)
        x = x + s.o(a)
        return x + s.mlp(s.n2(x))


def layer_speed(moe):
    blk = Block(moe).to(DEV)
    if ACC and not CUDA: blk = blk.to(DT)                           # other accelerators: plain bf16, no autocast
    bits = sum(m.bits for m in blk.modules() if isinstance(m, LB))
    active = bits if not moe else bits - sum(m.bits for m in list(blk.up) + list(blk.down)) * (1 - TOPK / E)
    best = None
    for B in ([8, 4, 2, 1] if ACC else ([1] if FULL_CPU else [2])):                       # biggest batch that fits
        try:
            x = torch.randn(B, T, D, device=DEV, dtype=DT, requires_grad=True)
            def step():
                with torch.autocast(DEV, DT, enabled=CUDA or (not ACC and DT != torch.float32)):
                    y = blk(x)
                y.float().pow(2).mean().backward()
            if CUDA: torch.cuda.reset_peak_memory_stats()
            dt = timeit(step, 2, 5)
            peak = torch.cuda.max_memory_allocated() / 2**30 if CUDA else 0
            best = (B, dt, peak); break
        except (torch.OutOfMemoryError, RuntimeError) as e:
            if B == 1: raise
            print(f"  (batch {B} did not fit: {str(e)[:80]})")
            if CUDA: torch.cuda.empty_cache()
    B, dt, peak = best
    return dict(B=B, t=dt, chars_per_s=B * T / (L * dt), bits_layer=bits, active_layer=active, peak=peak)


print(f"\none layer of the 1B char model (d {D}, {H} heads, context {T}, LittleBit {BPW} bpw), forward + backward:")
R = {}
for moe in ((False,) if DENSE_ONLY else (False, True)):
    r = layer_speed(moe); R[moe] = r
    name = "MoE 8x4096 top-2" if moe else "dense MLP 8192"
    print(f"  {name:17s}: batch {r['B']} x {T} chars in {r['t'] * 1000:.0f} ms | layer bits {r['bits_layer'] / 8 / 2**20:.2f} MB "
          f"| peak memory {r['peak']:.1f} GB")

# ---- 3. extrapolate to 24 layers and typical data sizes
w_dense = L * (4 * D * D + 2 * D * FF); w_moe = L * (4 * D * D + E * 2 * D * FFE)
print(f"\nfull model ({L} layers):")
print(f"  dense: {w_dense / 1e9:.2f}B weights, file ~{L * R[False]['bits_layer'] / 8 / 2**20:.0f} MB at {BPW} bpw | "
      f"~{R[False]['chars_per_s']:,.0f} chars/s training (24 x one layer; real runs ~10-20% slower)")
if True in R:
    print(f"  MoE  : {w_moe / 1e9:.2f}B weights ({(L * R[True]['active_layer']) / (L * R[True]['bits_layer']) * w_moe / 1e9:.2f}B active), "
          f"file ~{L * R[True]['bits_layer'] / 8 / 2**20:.0f} MB | ~{R[True]['chars_per_s']:,.0f} chars/s training")
print("\ntraining time on this device (no restarts):")
for label, moe, sizes in (("dense 1B", False, (2e9, 5e9, 10e9)), ("MoE 3.6B/1.2B active", True, (5e9, 10e9, 20e9))):
    if moe not in R: continue
    cps = R[moe]["chars_per_s"] * 0.85
    print("  " + label + ": " + " | ".join(f"{s / 1e9:.0f}B chars {s / cps / 3600:,.0f} h" for s in sizes))
print("\n(copy everything above into the chat)")
