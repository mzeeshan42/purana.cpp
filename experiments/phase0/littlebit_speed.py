"""
LittleBit speed + memory test with RANDOM ("garbage") weights, CPU only, no downloads.

Quality doesn't matter for speed: a 7B model with random weights does exactly the same
amount of math and memory traffic as the real one. So we build Llama-2-7B-SHAPED layers
(hidden 4096, MLP 11008, 32 layers) and time them.

Compared, per transformer block (q, k, v, o, gate, up, down projections):
  * Dense FP32            - what a normal model does (y = W x)
  * LittleBit (float)     - y = h * (Us @ (l * (Vs^T @ (g * x)))), 2 paths, signs kept as float +-1
  * LittleBit (packed)    - same math, but signs stored as real bits (8 per byte) and
                            unpacked on the fly -> this is the real memory footprint
Batch 1 = generating one token at a time (chat). Batch 64 = reading a prompt.
Note: only the linear layers are timed (they are ~all of the weights). Attention math,
embeddings and LM head are left out for every method equally.
"""
import math, time, statistics, sys
import torch

torch.manual_seed(0)
torch.set_grad_enabled(False)
LAYERS = 32
SHAPES = {"q": (4096, 4096), "k": (4096, 4096), "v": (4096, 4096), "o": (4096, 4096),
          "gate": (11008, 4096), "up": (11008, 4096), "down": (4096, 11008)}   # (d_out, d_in)
BPWS = [1.0, 0.55, 0.3, 0.1]
SHIFTS = torch.arange(8, dtype=torch.uint8)

def rank_for(dout, din, bpw):
    """rank per path: 2 paths x (r*(dout+din) sign bits + 16*(dout+din+r) scale bits) = budget"""
    per_path = bpw * dout * din / 2
    return max(1, int((per_path - 16 * (dout + din)) / (dout + din + 16)))

def pack(signs):            # signs: (r, n) of +-1 float  ->  (r, ceil(n/8)) uint8
    r, n = signs.shape
    b = (signs > 0).to(torch.uint8)
    pad = (-n) % 8
    if pad: b = torch.cat([b, torch.zeros(r, pad, dtype=torch.uint8)], 1)
    return (b.view(r, -1, 8) << SHIFTS).sum(-1, dtype=torch.uint8), n

def unpack(p, n):           # (r, n/8) uint8 -> (r, n) float +-1
    bits = (p.unsqueeze(-1) >> SHIFTS) & 1
    return bits.view(p.shape[0], -1)[:, :n].float() * 2 - 1

class Dense:
    def __init__(s, dout, din): s.W = torch.randn(dout, din) / math.sqrt(din)
    def __call__(s, x): return x @ s.W.T
    def nbytes(s): return s.W.numel() * 4

class LittleBit:
    """two paths of  diag(h) sign(U) diag(l) sign(V)^T diag(g)"""
    def __init__(s, dout, din, r, packed):
        s.packed, s.paths = packed, []
        for _ in range(2):
            U = torch.randn(dout, r).sign(); V = torch.randn(din, r).sign()
            h, g, l = torch.rand(dout), torch.rand(din), torch.rand(r)
            if packed:
                s.paths.append((pack(U.T.contiguous()), pack(V.T.contiguous()), h, g, l))
            else:
                s.paths.append((U.contiguous(), V.T.contiguous(), h, g, l))   # Us (dout,r), Vt (r,din)
    def __call__(s, x):
        y = 0
        for U, V, h, g, l in s.paths:
            if s.packed:
                Ut, Vt = unpack(*U), unpack(*V)        # (r,dout), (r,din)
                t = ((x * g) @ Vt.T) * l
                y = y + (t @ Ut) * h
            else:
                t = ((x * g) @ V.T) * l
                y = y + (t @ U.T) * h
        return y
    def nbytes(s):   # sign bits as stored + scales counted as FP16 (as in the paper)
        tot = 0
        for U, V, h, g, l in s.paths:
            if s.packed: tot += U[0].numel() + V[0].numel()
            else:        tot += (U.numel() + V.numel()) // 8
            tot += 2 * (h.numel() + g.numel() + l.numel())
        return tot

def time_block(layers, batch, reps):
    xs = {din: torch.randn(batch, din) for din in (4096, 11008)}
    def run():
        for name, f in layers.items(): f(xs[SHAPES[name][1]])
    for _ in range(3): run()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); run(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)

print(f"CPU threads used by PyTorch: {torch.get_num_threads()}")
print("Llama-2-7B-shaped linear layers, random weights. Times are for ALL 32 layers (one block timed x32).\n")

# sanity check: packed and float versions give identical outputs
torch.manual_seed(1); a = LittleBit(512, 256, 8, packed=False)
b = LittleBit.__new__(LittleBit); b.packed = True
b.paths = [(pack(U.T.contiguous()), pack(Vt), h, g, l) for U, Vt, h, g, l in a.paths]
x = torch.randn(1, 256); print(f"packed vs float LittleBit max diff: {(a(x) - b(x)).abs().max().item():.2e}\n")

rows = []
def bench(label, make, reps=15):
    layers = {n: make(*SHAPES[n]) for n in SHAPES}
    mb = sum(f.nbytes() for f in layers.values()) * LAYERS / 2**20
    t1 = time_block(layers, 1, reps) * LAYERS
    t64 = time_block(layers, 64, max(3, reps // 3)) * LAYERS
    rows.append((label, mb, t1, t64))
    print(f"{label:34s} weights {mb:9.0f} MB | 1 token: {t1*1000:8.1f} ms = {1/t1:6.1f} tok/s"
          f" | 64-token prompt: {64/t64:7.1f} tok/s", flush=True)
    del layers

bench("Dense FP32", lambda o, i: Dense(o, i), reps=5)
for bpw in BPWS:
    r = rank_for(4096, 11008, bpw)
    bench(f"LittleBit {bpw:<4} BPW float (r~{r})", lambda o, i, b=bpw: LittleBit(o, i, rank_for(o, i, b), False))
    bench(f"LittleBit {bpw:<4} BPW packed", lambda o, i, b=bpw: LittleBit(o, i, rank_for(o, i, b), True))

d = rows[0]
print("\nvs Dense FP32 (1-token speed / memory):")
for label, mb, t1, t64 in rows[1:]:
    print(f"  {label:34s} {d[2]/t1:5.1f}x faster  {d[1]/mb:6.1f}x smaller")
print(f"\n(Dense FP16 would be {d[1]/2:.0f} MB, the usual baseline the paper compares against.)")
