"""
RX 640 (2 GB GDDR5) head-to-head: a model that REALLY fits, dense FP16 vs LittleBit.

Model: Llama-2-7B width (hidden 4096, MLP 11008) but only as many layers as a dense
FP16 copy can hold in 2 GB (4 layers ~ 1.6 GB). Random weights.
A real forward pass per token, with data flowing layer to layer:
    hn = rmsnorm(h); qkv = Wqkv hn; h += Wo v          (attention math itself skipped)
    hn = rmsnorm(h); gu = Wgateup hn; m = silu(g)*u; h += Wdown m

Launch fusion (fewer, bigger GPU jobs than last time):
  * q,k,v are one job, gate+up are one job (they share their input)
  * both LittleBit paths are done in the same job
  * a whole token is queued and the GPU is waited on once
Every single job is a few ms, far below the ~2 s Windows driver-reset (TDR) limit.

usage: python littlebit_rx640.py [layers]
"""
import sys, time, statistics, gc
import numpy as np
import pyopencl as cl

H, F = 4096, 11008
rng = np.random.default_rng(0)

SRC = r"""
__kernel void dense_h(__global const half* W, __global const float* x, int x_off,
                      __global float* y, int din, int accumulate) {
    const int row = get_group_id(0), lid = get_local_id(0);
    __local float red[64];
    __global const half* wr = W + (size_t)row * din;
    __global const float* xx = x + x_off;
    float acc = 0.0f;
    for (int j = lid; j < din / 8; j += 64) {
        const float8 w = vload_half8(j, wr), v = vload8(j, xx);
        acc += dot(w.lo, v.lo) + dot(w.hi, v.hi);
    }
    red[lid] = acc; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) { if (lid < s) red[lid] += red[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    if (lid == 0) y[row] = accumulate ? y[row] + red[0] : red[0];
}
/* LittleBit step A, all paths of a group at once: t = l * sign(V)^T (g * x), one work-group per rank */
__kernel void lb_rank(__global const uint* Vp, __global const float* x, int x_off,
                      __global const float* G, __global const float* L,
                      __global const int* rpath, __global const int* rlocal, __global const int* meta,
                      __global float* t, int nw_in, int din) {
    const int k = get_group_id(0), lid = get_local_id(0);
    __local float red[64];
    const int p = rpath[k];
    __global const float* g = G + (size_t)p * din;
    __global const float* xx = x + x_off;
    __global const uint* vr = Vp + (size_t)k * nw_in;
    float acc = 0.0f;
    for (int w = lid; w < nw_in; w += 64) {
        const uint word = vr[w];
        const int j0 = w * 32;
        for (int b = 0; b < 32; b++) { const float v = xx[j0 + b] * g[j0 + b]; acc += ((word >> b) & 1u) ? v : -v; }
    }
    red[lid] = acc; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) { if (lid < s) red[lid] += red[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    if (lid == 0) t[meta[p * 5] + rlocal[k]] = red[0] * L[k];
}
/* LittleBit step B, all matrices of a group, both paths: y = sum_p h_p * sign(U_p) t_p, one thread per row */
__kernel void lb_out(__global const uint* U, __global const float* t, __global const float* Hs,
                     __global const int* meta, __global const int* mstart, int nm,
                     __global float* y, int accumulate) {
    const int i = get_global_id(0);
    if (i >= mstart[nm]) return;
    int m = 0; while (i >= mstart[m + 1]) m++;
    const int li = i - mstart[m];
    float out = 0.0f;
    for (int pp = 0; pp < 2; pp++) {
        __global const int* me = meta + (2 * m + pp) * 5;
        const int toff = me[0], nw = me[1], uoff = me[2], hoff = me[3], dout = me[4];
        float acc = 0.0f;
        for (int w = 0; w < nw; w++) {
            const uint word = U[uoff + w * dout + li];
            for (int b = 0; b < 32; b++) { const float v = t[toff + w * 32 + b]; acc += ((word >> b) & 1u) ? v : -v; }
        }
        out += Hs[hoff + li] * acc;
    }
    y[i] = accumulate ? y[i] + out : out;
}
__kernel void rmsnorm(__global const float* x, __global float* y, int n) {
    const int lid = get_local_id(0);
    __local float red[256];
    float s = 0.0f;
    for (int j = lid; j < n; j += 256) s += x[j] * x[j];
    red[lid] = s; barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 128; k > 0; k >>= 1) { if (lid < k) red[lid] += red[lid + k]; barrier(CLK_LOCAL_MEM_FENCE); }
    const float inv = rsqrt(red[0] / n + 1e-6f);
    for (int j = lid; j < n; j += 256) y[j] = x[j] * inv;
}
__kernel void silu_mul(__global const float* gu, __global float* m, int n) {
    const int j = get_global_id(0);
    if (j < n) { const float g = gu[j]; m[j] = g / (1.0f + exp(-g)) * gu[n + j]; }
}
"""

import os
dev = next(d for p in cl.get_platforms() for d in p.get_devices() if d.name == os.environ.get("LB_DEVICE", "gfx804"))
ctx = cl.Context([dev]); q = cl.CommandQueue(ctx)
prg0 = cl.Program(ctx, SRC).build(options="-cl-fast-relaxed-math")
class _K: pass
prg = _K()                      # build each kernel object ONCE and reuse it
for _n in ("dense_h", "lb_rank", "lb_out", "rmsnorm", "silu_mul"): setattr(prg, _n, cl.Kernel(prg0, _n))
mf = cl.mem_flags
def ro(a): return cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))
def rw(nfloats): return cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.zeros(nfloats, np.float32))
def read(buf, n):
    out = np.empty(n, np.float32); cl.enqueue_copy(q, out, buf); q.finish(); return out

# ------------------------------------------------------------------ dense FP16 group
class DenseGroup:
    def __init__(self, douts, din, W=None):
        self.D, self.din = sum(douts), din
        if W is None:
            W = (rng.standard_normal((self.D, din), dtype=np.float32) / np.sqrt(din)).astype(np.float16)
        self.W = ro(W); self.nbytes = W.nbytes
    def __call__(self, x, x_off, y, acc):
        prg.dense_h(q, (self.D * 64,), (64,), self.W, x, np.int32(x_off), y, np.int32(self.din), np.int32(acc))

# ------------------------------------------------------------------ LittleBit group
def rank_for(dout, din, bpw):
    return max(1, int((bpw * dout * din / 2 - 16 * (dout + din)) / (dout + din + 16)))

def make_path(dout, din, r):
    nw_r = (r + 31) // 32
    return dict(dout=dout, din=din, r=r, nw_r=nw_r,
                Vp=rng.integers(0, 2**32, (r, din // 32), dtype=np.uint32),
                UpT=rng.integers(0, 2**32, (nw_r, dout), dtype=np.uint32),
                h=rng.random(dout, dtype=np.float32), g=rng.random(din, dtype=np.float32),
                l=(rng.random(r, dtype=np.float32) / r))

class LBGroup:
    def __init__(self, douts, din, bpw=None, paths=None):
        if paths is None:
            paths = [make_path(o, din, rank_for(o, din, bpw)) for o in douts for _ in range(2)]
        self.paths, self.din = paths, din
        self.R = sum(p["r"] for p in paths)
        meta, toff, uoff, hoff = [], 0, 0, 0
        for p in paths:
            meta += [toff, p["nw_r"], uoff, hoff, p["dout"]]
            toff += p["nw_r"] * 32; uoff += p["UpT"].size; hoff += p["dout"]
        mstart = np.cumsum([0] + list(douts)).astype(np.int32)
        self.nm, self.D = len(douts), int(mstart[-1])
        self.Vp = ro(np.concatenate([p["Vp"] for p in paths]))
        self.U = ro(np.concatenate([p["UpT"].ravel() for p in paths]))
        self.G = ro(np.stack([p["g"] for p in paths])); self.L = ro(np.concatenate([p["l"] for p in paths]))
        self.Hs = ro(np.concatenate([p["h"] for p in paths]))
        self.rpath = ro(np.concatenate([np.full(p["r"], i, np.int32) for i, p in enumerate(paths)]))
        self.rlocal = ro(np.concatenate([np.arange(p["r"], dtype=np.int32) for p in paths]))
        self.meta, self.mstart = ro(np.array(meta, np.int32)), ro(mstart)
        self.t = rw(toff)
        self.nbytes = sum(p["Vp"].nbytes + p["UpT"].nbytes + 2 * (p["dout"] + p["din"] + p["r"]) for p in paths)
    def __call__(self, x, x_off, y, acc):
        prg.lb_rank(q, (self.R * 64,), (64,), self.Vp, x, np.int32(x_off), self.G, self.L,
                    self.rpath, self.rlocal, self.meta, self.t, np.int32(self.din // 32), np.int32(self.din))
        prg.lb_out(q, (((self.D + 63) // 64) * 64,), (64,), self.U, self.t, self.Hs, self.meta, self.mstart,
                   np.int32(self.nm), y, np.int32(acc))

def lb_reference(paths, x, douts):
    out = []
    for m in range(len(douts)):
        y = 0
        for p in paths[2 * m: 2 * m + 2]:
            V = ((p["Vp"][..., None] >> np.arange(32, dtype=np.uint32)) & 1).reshape(p["r"], -1).astype(np.float32) * 2 - 1
            U = ((p["UpT"].T[..., None] >> np.arange(32, dtype=np.uint32)) & 1).reshape(p["dout"], -1)[:, :p["r"]].astype(np.float32) * 2 - 1
            y = y + p["h"] * (U @ ((V @ (p["g"] * x)) * p["l"]))
        out.append(y)
    return np.concatenate(out)

# ------------------------------------------------------------------ model
class Model:
    def __init__(self, layers, make):
        self.layers = [(make([H, H, H], H), make([H], H), make([F, F], H), make([H], F)) for _ in range(layers)]
        self.nbytes = sum(g.nbytes for L in self.layers for g in L)
        self.h, self.hn = rw(H), rw(H)
        self.qkv, self.gu, self.m = rw(3 * H), rw(2 * F), rw(F)
        cl.enqueue_copy(q, self.h, rng.standard_normal(H).astype(np.float32)); q.finish()
    def token(self):
        for qkv, o, gu, down in self.layers:
            prg.rmsnorm(q, (256,), (256,), self.h, self.hn, np.int32(H))
            qkv(self.hn, 0, self.qkv, 0)
            o(self.qkv, 2 * H, self.h, 1)                  # v slice stands in for the attention output
            prg.rmsnorm(q, (256,), (256,), self.h, self.hn, np.int32(H))
            gu(self.hn, 0, self.gu, 0)
            prg.silu_mul(q, (((F + 63) // 64) * 64,), (64,), self.gu, self.m, np.int32(F))
            down(self.m, 0, self.h, 1)
        q.finish()

def bench(label, model, reps=10):
    model.token(); model.token()
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); model.token(); ts.append(time.perf_counter() - t)
    t = statistics.median(ts)
    h = read(model.h, H)
    print(f"{label:44s} {model.nbytes / 2**20:8.1f} MB | {t * 1000:7.1f} ms/token = {1 / t:6.1f} tok/s | "
          f"weights read at {model.nbytes / t / 1e9:5.1f} GB/s | output finite: {np.isfinite(h).all()}", flush=True)
    return t

# ------------------------------------------------------------------ main
print(f"device: {dev.name} = RX 640, {dev.max_compute_units} CUs, {dev.global_mem_size >> 20} MB GDDR5\n")

print("correctness:")
Wt = (rng.standard_normal((300, H), dtype=np.float32) / 64).astype(np.float16)
x = rng.standard_normal(3 * H).astype(np.float32); xb = ro(x); yb = rw(300)
DenseGroup([300], H, W=Wt)(xb, H, yb, 0)
ref = Wt.astype(np.float32) @ x[H:2 * H]
print(f"  dense FP16 kernel        max rel err {np.abs(read(yb, 300) - ref).max() / np.abs(ref).max():.1e}")
douts = [512, 300, 700]
g = LBGroup(douts, H, paths=[make_path(o, H, r) for o, r in zip([512, 512, 300, 300, 700, 700], [40, 40, 70, 70, 9, 9])])
yb = rw(sum(douts)); g(xb, H, yb, 0)
ref = lb_reference(g.paths, x[H:2 * H], douts)
print(f"  LittleBit fused kernels  max rel err {np.abs(read(yb, sum(douts)) - ref).max() / np.abs(ref).max():.1e}\n")
del g, Wt

per_layer = 2 * (4 * H * H + 3 * H * F)
L = int(sys.argv[1]) if len(sys.argv) > 1 else int(dev.global_mem_size * 0.85 // per_layer)
print(f"Model: 7B width, {L} layers (dense FP16 needs {per_layer / 2**20:.0f} MB per layer -> {L} fit in 2 GB)\n")

m = Model(L, lambda douts, din: DenseGroup(douts, din))
t_dense = bench(f"Dense FP16, {L} layers", m)
del m; gc.collect()
res = []
for bpw in (0.1, 0.3, 0.55, 1.0):
    m = Model(L, lambda douts, din, b=bpw: LBGroup(douts, din, b))
    res.append((bpw, bench(f"LittleBit {bpw} BPW, same {L} layers", m), m.nbytes)); del m; gc.collect()

print("\nSame memory as the dense model: how big a LittleBit model fits?")
for bpw, t, nb in res:
    print(f"  {bpw:4} BPW: {t_dense / t:5.1f}x faster than dense; the {L}-layer dense memory would hold "
          f"~{int(L * (per_layer) / (nb / L))} LittleBit layers")

print("\nFull 32-layer 7B-shaped LittleBit model on the RX 640 (dense would need ~12.6 GB):")
for bpw in (0.1, 0.3):
    m = Model(32, lambda douts, din, b=bpw: LBGroup(douts, din, b))
    bench(f"LittleBit {bpw} BPW, 32 layers", m); del m; gc.collect()
print("\n(attention score/softmax math and embeddings/LM head are left out, same for every model)")
