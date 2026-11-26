"""
LittleBit with REAL 1-bit kernels, random ("garbage") weights, Llama-2-7B shapes.

Signs are stored as bits (32 per uint32) and the kernels read the bits directly,
no unpacking. One LittleBit path computes
    t = l * (sign(V)^T (g * x))      kernel A: one work-group per rank, reduce over d_in
    y += h * (sign(U) t)             kernel B: one thread per output row
and there are 2 paths per layer.

Devices: every OpenCL GPU found (RX 640, Radeon integrated) + a numba CPU kernel.
Baseline: dense FP32 W x. A dense 7B model does NOT fit in 2 GB, so for dense we
time one block and multiply by 32 (estimate). LittleBit at 0.1 BPW: the WHOLE
32-layer model is uploaded and timed for real.

Windows resets the GPU driver if one launch runs > ~2 s (TDR). Every launch here
is a single layer (milliseconds), and the queue is drained after each layer.

usage: python littlebit_gpu.py [bpw ...]      default: 0.1 0.3
"""
import sys, time, statistics, math
import numpy as np
import pyopencl as cl
from numba import njit, prange

LAYERS = 32
SHAPES = [("q", 4096, 4096), ("k", 4096, 4096), ("v", 4096, 4096), ("o", 4096, 4096),
          ("gate", 11008, 4096), ("up", 11008, 4096), ("down", 4096, 11008)]   # (name, d_out, d_in)
BPWS = [float(b) for b in sys.argv[1:]] or [0.1, 0.3]
rng = np.random.default_rng(0)

def rank_for(dout, din, bpw):
    per_path = bpw * dout * din / 2
    return max(1, int((per_path - 16 * (dout + din)) / (dout + din + 16)))

# ------------------------------------------------------------------ random LittleBit layer
def make_path(dout, din, r):
    nw_in, nw_r = din // 32, (r + 31) // 32
    return dict(
        dout=dout, din=din, r=r, nw_in=nw_in, nw_r=nw_r,
        Vp=rng.integers(0, 2**32, (r, nw_in), dtype=np.uint32),        # bit b of word w = sign V[w*32+b, k]
        UpT=rng.integers(0, 2**32, (nw_r, dout), dtype=np.uint32),     # bit b of word w = sign U[i, w*32+b]
        h=rng.random(dout, dtype=np.float32), g=rng.random(din, dtype=np.float32),
        l=rng.random(r, dtype=np.float32) / r)

def unpack_bits(words, n):          # (..., nw) uint32 -> (..., n) float +-1, bit b of word w = element w*32+b
    b = (words[..., None] >> np.arange(32, dtype=np.uint32)) & 1
    return (b.reshape(*words.shape[:-1], -1)[..., :n].astype(np.float32) * 2 - 1)

def reference(paths, x):            # plain numpy, float signs
    y = 0
    for p in paths:
        V = unpack_bits(p["Vp"], p["din"])                         # (r, din)
        U = unpack_bits(p["UpT"].T.copy(), p["r"])                 # (dout, r)
        t = (V @ (p["g"] * x)) * p["l"]
        y = y + p["h"] * (U @ t)
    return y

def layer_bytes(paths):             # bits as stored + scales as FP16
    return sum(p["Vp"].nbytes + p["UpT"].nbytes + 2 * (p["dout"] + p["din"] + p["r"]) for p in paths)

# ------------------------------------------------------------------ numba CPU kernel
@njit(parallel=True, fastmath=True, cache=True)
def nb_rank(Vp, xg, l, t):
    r, nw = Vp.shape
    for k in prange(r):
        acc = 0.0
        for w in range(nw):
            word = Vp[k, w]
            for b in range(32):
                v = xg[w * 32 + b]
                acc += v if (word >> b) & 1 else -v
        t[k] = acc * l[k]

@njit(parallel=True, fastmath=True, cache=True)
def nb_out(Up, t, h, y, accumulate):          # Up: (dout, nw_r) row-major for CPU
    dout, nw = Up.shape
    for i in prange(dout):
        acc = 0.0
        for w in range(nw):
            word = Up[i, w]
            for b in range(32):
                v = t[w * 32 + b]
                acc += v if (word >> b) & 1 else -v
        y[i] = (y[i] if accumulate else 0.0) + h[i] * acc

class CpuLB:
    name = "CPU numba (Ryzen 5 5500U)"
    def __init__(self, layers):
        self.layers = []
        for paths in layers:
            ps = []
            for p in paths:
                ps.append((p["Vp"], np.ascontiguousarray(p["UpT"].T), p["h"], p["g"], p["l"],
                           np.zeros(p["nw_r"] * 32, np.float32)))
            self.layers.append((ps, paths[0]["dout"]))
        self.x = {4096: rng.standard_normal(4096).astype(np.float32),
                  11008: rng.standard_normal(11008).astype(np.float32)}
    def run_layer(self, li, x):
        ps, dout = self.layers[li]
        y = np.empty(dout, np.float32)
        for pi, (Vp, Up, h, g, l, t) in enumerate(ps):
            nb_rank(Vp, x * g, l, t)
            nb_out(Up, t, h, y, pi > 0)
        return y
    def token(self):
        for li, (ps, dout) in enumerate(self.layers):
            self.run_layer(li, self.x[ps[0][3].shape[0]])

# ------------------------------------------------------------------ OpenCL kernels
SRC = r"""
__kernel void lb_rank(__global const uint* Vp, __global const float* x, __global const float* g,
                      __global const float* l, __global float* t, int nw) {
    const int k = get_group_id(0), lid = get_local_id(0);
    __local float red[64];
    float acc = 0.0f;
    for (int w = lid; w < nw; w += 64) {
        const uint word = Vp[k * nw + w];
        const int j0 = w * 32;
        for (int b = 0; b < 32; b++) {
            const float v = x[j0 + b] * g[j0 + b];
            acc += ((word >> b) & 1u) ? v : -v;
        }
    }
    red[lid] = acc; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) { if (lid < s) red[lid] += red[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    if (lid == 0) t[k] = red[0] * l[k];
}
__kernel void lb_out(__global const uint* UpT, __global const float* t, __global const float* h,
                     __global float* y, int dout, int nw, int accumulate) {
    const int i = get_global_id(0);
    if (i >= dout) return;
    float acc = 0.0f;
    for (int w = 0; w < nw; w++) {
        const uint word = UpT[w * dout + i];
        for (int b = 0; b < 32; b++) { const float v = t[w * 32 + b]; acc += ((word >> b) & 1u) ? v : -v; }
    }
    y[i] = (accumulate ? y[i] : 0.0f) + h[i] * acc;
}
__kernel void dense(__global const float* W, __global const float* x, __global float* y, int din) {
    const int row = get_group_id(0), lid = get_local_id(0);
    __local float red[64];
    float acc = 0.0f;
    __global const float* wr = W + (size_t)row * din;
    for (int j = lid; j < din; j += 64) acc += wr[j] * x[j];
    red[lid] = acc; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) { if (lid < s) red[lid] += red[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    if (lid == 0) y[row] = red[0];
}
"""

class GpuLB:
    def __init__(self, dev, layers):
        self.name = f"GPU {dev.name} ({dev.max_compute_units} CUs)"
        self.ctx = cl.Context([dev]); self.q = cl.CommandQueue(self.ctx)
        self.prg = cl.Program(self.ctx, SRC).build(options="-cl-fast-relaxed-math")
        self.k_rank, self.k_out, self.k_dense = self.prg.lb_rank, self.prg.lb_out, self.prg.dense
        mf = cl.mem_flags
        self.ro = lambda a: cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))
        self.layers = []
        for paths in layers:
            ps = []
            for p in paths:
                t = cl.Buffer(self.ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(p["nw_r"] * 32, np.float32))
                ps.append((self.ro(p["Vp"]), self.ro(p["UpT"]), self.ro(p["h"]), self.ro(p["g"]), self.ro(p["l"]), t,
                           p["r"], p["nw_in"], p["nw_r"], p["dout"], p["din"]))
            y = cl.Buffer(self.ctx, mf.READ_WRITE, paths[0]["dout"] * 4)
            self.layers.append((ps, y))
        self.x = {n: self.ro(rng.standard_normal(n).astype(np.float32)) for n in (4096, 11008)}
    def enqueue_layer(self, li, xbuf):
        ps, y = self.layers[li]
        for pi, (Vp, UpT, h, g, l, t, r, nw_in, nw_r, dout, din) in enumerate(ps):
            self.k_rank(self.q, (r * 64,), (64,), Vp, xbuf, g, l, t, np.int32(nw_in))
            self.k_out(self.q, (((dout + 63) // 64) * 64,), (64,), UpT, t, h, y,
                       np.int32(dout), np.int32(nw_r), np.int32(pi > 0))
        return y
    def run_layer(self, li, x):
        ps, y = self.layers[li]
        self.enqueue_layer(li, self.ro(x))
        out = np.empty(ps[0][9], np.float32); cl.enqueue_copy(self.q, out, y); self.q.finish()
        return out
    def token(self):
        for li, (ps, y) in enumerate(self.layers):
            self.enqueue_layer(li, self.x[ps[0][10]])
            self.q.finish()                      # one layer per drain: stays far under the TDR limit
    def dense_block_time(self, reps=5):
        mf = cl.mem_flags; bufs = []
        for _, dout, din in SHAPES:
            W = (rng.standard_normal((dout, din), dtype=np.float32) / math.sqrt(din))
            bufs.append((self.ro(W), cl.Buffer(self.ctx, mf.READ_WRITE, dout * 4), dout, din)); del W
        def run():
            for W, y, dout, din in bufs:
                self.k_dense(self.q, (dout * 64,), (64,), W, self.x[din], y, np.int32(din)); self.q.finish()
        run(); ts = []
        for _ in range(reps):
            t = time.perf_counter(); run(); ts.append(time.perf_counter() - t)
        del bufs
        return statistics.median(ts)

def time_tokens(eng, reps=7):
    eng.token(); eng.token()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); eng.token(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)

# ------------------------------------------------------------------ main
devs = [d for p in cl.get_platforms() for d in p.get_devices()]
print("devices:", ", ".join(f"{d.name} ({d.max_compute_units} CUs, {d.global_mem_size >> 20} MB)" for d in devs))

# 1) correctness on one real-size layer
print("\ncorrectness check, one 11008x4096 LittleBit layer (rank 133 x 2 paths) vs numpy reference:")
paths = [make_path(11008, 4096, 133) for _ in range(2)]
x = rng.standard_normal(4096).astype(np.float32)
ref = reference(paths, x)
engines = [CpuLB([paths])] + [GpuLB(d, [paths]) for d in devs]
for e in engines:
    out = e.run_layer(0, x)
    print(f"  {e.name:40s} max rel err {np.abs(out - ref).max() / np.abs(ref).max():.1e}")
del engines

# 2) dense baselines (one block x 32)
print("\nDense FP32 baseline (one block timed, x32 - a dense 7B does NOT fit in these GPUs):")
dense = {}
import torch
torch.manual_seed(0); torch.set_grad_enabled(False)
Ws = [torch.randn(o, i) / math.sqrt(i) for _, o, i in SHAPES]; xs = {n: torch.randn(n) for n in (4096, 11008)}
def cpu_dense():
    for W in Ws: W @ xs[W.shape[1]]
cpu_dense(); ts = []
for _ in range(5):
    t = time.perf_counter(); cpu_dense(); ts.append(time.perf_counter() - t)
dense["CPU"] = statistics.median(ts) * LAYERS; del Ws
print(f"  {'CPU PyTorch FP32':40s} {dense['CPU'] * 1000:8.1f} ms/token = {1 / dense['CPU']:5.2f} tok/s")
for d in devs:
    g = GpuLB(d, [])
    tt = g.dense_block_time() * LAYERS; dense[d.name] = tt
    print(f"  {g.name:40s} {tt * 1000:8.1f} ms/token = {1 / tt:5.2f} tok/s")
    del g

# 3) full 32-layer LittleBit model, really resident on each device
for bpw in BPWS:
    t0 = time.time()
    layers = [[make_path(o, i, rank_for(o, i, bpw)) for _ in range(2)] for _ in range(LAYERS) for _, o, i in SHAPES]
    mb = sum(layer_bytes(p) for p in layers) / 2**20
    print(f"\nLittleBit {bpw} BPW, whole 32-layer model resident: {mb:.0f} MB of weights "
          f"(ranks {rank_for(4096, 4096, bpw)}/{rank_for(11008, 4096, bpw)}), built in {time.time() - t0:.0f}s")
    makers = [lambda: CpuLB(layers)] + [(lambda d=d: GpuLB(d, layers)) for d in devs]
    for make in makers:                       # build one engine at a time, free it before the next
        e = make()
        tt = time_tokens(e)
        base = dense["CPU"] if e.name.startswith("CPU") else dense[e.name.split("GPU ")[1].split(" (")[0]]
        print(f"  {e.name:40s} {tt * 1000:8.1f} ms/token = {1 / tt:6.2f} tok/s   "
              f"({base / tt:5.1f}x vs dense on same device, {dense['CPU'] / tt:5.1f}x vs CPU dense)", flush=True)
        del e; import gc; gc.collect()
print("\n(linear layers only; attention, embeddings and LM head not included for any method)")
