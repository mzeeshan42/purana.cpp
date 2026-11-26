"""
How fast can a tiny LittleBit model go when it fits in cache?

7B-width layers (4096 / 11008) at 0.1 BPW = ~2.6 MB per layer.
Sweep 1, 2, 4, 8, 16, 32 layers on: integrated Radeon (gfx902), RX 640 (gfx804),
and the CPU (numba kernels). 1-2 layers (2.6 / 5.2 MB) fit in the Ryzen's 8 MB L3.

Reuses the kernels/model from littlebit_rx640.py (everything above its "main" marker).
"""
import os, time, statistics
import numpy as np
from numba import njit, prange

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = open(os.path.join(HERE, "littlebit_rx640.py"), encoding="utf-8-sig").read() \
    .split("# ------------------------------------------------------------------ main")[0]
BPW, SWEEP = 0.1, [1, 2, 4, 8, 16, 32]
H, F = 4096, 11008

def load_gpu(name):
    os.environ["LB_DEVICE"] = name
    ns = {"__name__": f"lb_{name}"}
    exec(LIB, ns)
    return ns

def time_it(fn, budget_s=1.5):
    fn(); fn()
    t = time.perf_counter(); fn(); one = time.perf_counter() - t
    reps = max(10, min(500, int(budget_s / max(one, 1e-6))))
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return statistics.median(ts)

# ------------------------------------------------------------------ CPU (numba) version of the same model
@njit(parallel=True, fastmath=True, cache=True)
def nb_rank(Vp, x, G, L, rpath, rlocal, toffp, t):
    R, nw = Vp.shape
    for k in prange(R):
        p = rpath[k]; acc = 0.0
        for w in range(nw):
            word = Vp[k, w]; j0 = w * 32
            for b in range(32):
                v = x[j0 + b] * G[p, j0 + b]
                acc += v if (word >> b) & 1 else -v
        t[toffp[p] + rlocal[k]] = acc * L[k]

@njit(parallel=True, fastmath=True, cache=True)
def nb_out(U, t, Hs, meta, mstart, y, accumulate):
    nm = mstart.shape[0] - 1
    for i in prange(mstart[nm]):
        m = 0
        while i >= mstart[m + 1]: m += 1
        li = i - mstart[m]; out = 0.0
        for pp in range(2):
            base = (2 * m + pp) * 5
            toff, nw, uoff, hoff, dout = meta[base], meta[base + 1], meta[base + 2], meta[base + 3], meta[base + 4]
            a = 0.0
            for w in range(nw):
                word = U[uoff + w * dout + li]
                for b in range(32):
                    v = t[toff + w * 32 + b]
                    a += v if (word >> b) & 1 else -v
            out += Hs[hoff + li] * a
        y[i] = y[i] + out if accumulate else out

class CpuGroup:
    def __init__(self, ns, douts, din):
        paths = [ns["make_path"](o, din, ns["rank_for"](o, din, BPW)) for o in douts for _ in range(2)]
        self.paths = paths
        meta, toffs, toff, uoff, hoff = [], [], 0, 0, 0
        for p in paths:
            meta += [toff, p["nw_r"], uoff, hoff, p["dout"]]; toffs.append(toff)
            toff += p["nw_r"] * 32; uoff += p["UpT"].size; hoff += p["dout"]
        self.meta, self.toffp = np.array(meta, np.int64), np.array(toffs, np.int64)
        self.mstart = np.cumsum([0] + list(douts)).astype(np.int64)
        self.Vp = np.concatenate([p["Vp"] for p in paths])
        self.U = np.concatenate([p["UpT"].ravel() for p in paths])
        self.G = np.stack([p["g"] for p in paths]); self.L = np.concatenate([p["l"] for p in paths])
        self.Hs = np.concatenate([p["h"] for p in paths])
        self.rpath = np.concatenate([np.full(p["r"], i, np.int64) for i, p in enumerate(paths)])
        self.rlocal = np.concatenate([np.arange(p["r"], dtype=np.int64) for p in paths])
        self.t = np.zeros(toff, np.float32)
        self.nbytes = sum(p["Vp"].nbytes + p["UpT"].nbytes + 2 * (p["dout"] + p["din"] + p["r"]) for p in paths)
    def __call__(self, x, y, acc):
        nb_rank(self.Vp, x, self.G, self.L, self.rpath, self.rlocal, self.toffp, self.t)
        nb_out(self.U, self.t, self.Hs, self.meta, self.mstart, y, acc)

def rms(x): return x / np.sqrt((x * x).mean() + 1e-6)

class CpuModel:
    def __init__(self, ns, layers):
        mk = lambda douts, din: CpuGroup(ns, douts, din)
        self.layers = [(mk([H, H, H], H), mk([H], H), mk([F, F], H), mk([H], F)) for _ in range(layers)]
        self.nbytes = sum(g.nbytes for L in self.layers for g in L)
        self.h = np.random.default_rng(1).standard_normal(H).astype(np.float32)
        self.qkv, self.gu = np.zeros(3 * H, np.float32), np.zeros(2 * F, np.float32)
    def token(self):
        for qkv, o, gu, down in self.layers:
            qkv(rms(self.h), self.qkv, False)
            o(np.ascontiguousarray(self.qkv[2 * H:]), self.h, True)
            gu(rms(self.h), self.gu, False)
            g = self.gu[:F]; m = (g / (1 + np.exp(-g)) * self.gu[F:]).astype(np.float32)
            down(m, self.h, True)

# ------------------------------------------------------------------ run
results = {}
gpus = [("gfx902", "iGPU Radeon (Vega 7)"), ("gfx804", "RX 640")]
for name, label in gpus:
    ns = load_gpu(name)
    print(f"\n=== {label} ({name}) ===", flush=True)
    for L in SWEEP:
        m = ns["Model"](L, lambda douts, din: ns["LBGroup"](douts, din, BPW))
        t = time_it(m.token)
        results[(label, L)] = t
        print(f"  {L:2d} layers  {m.nbytes / 2**20:6.1f} MB  {t * 1000:7.2f} ms/token  {1 / t:8.1f} tok/s  "
              f"({t / L * 1000:.2f} ms per layer)", flush=True)
        del m

print("\n=== CPU, numba (Ryzen 5 5500U, 8 MB L3) ===", flush=True)
# reuse the last loaded namespace (only make_path / rank_for / lb_reference are needed here)
# correctness of the CPU group vs numpy reference
g = CpuGroup(ns, [512, 300], H); x = np.random.default_rng(2).standard_normal(H).astype(np.float32)
y = np.zeros(812, np.float32); g(x, y, False)
ref = ns["lb_reference"](g.paths, x, [512, 300])
print(f"  correctness: max rel err {np.abs(y - ref).max() / np.abs(ref).max():.1e}")
for L in SWEEP:
    m = CpuModel(ns, L)
    t = time_it(m.token)
    results[("CPU", L)] = t
    print(f"  {L:2d} layers  {m.nbytes / 2**20:6.1f} MB  {t * 1000:7.2f} ms/token  {1 / t:8.1f} tok/s  "
          f"({t / L * 1000:.2f} ms per layer)", flush=True)
    del m

print("\nsummary, tokens/s (0.1 BPW, 7B-width layers):")
print(f"  {'layers':>6s} {'MB':>6s} " + " ".join(f"{d:>22s}" for d in ["iGPU Radeon (Vega 7)", "RX 640", "CPU"]))
for L in SWEEP:
    print(f"  {L:6d} {L * 2.6:6.1f} " + " ".join(f"{1 / results[(d, L)]:22.1f}" for d in ["iGPU Radeon (Vega 7)", "RX 640", "CPU"]))
