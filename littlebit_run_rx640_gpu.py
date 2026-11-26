"""
Trained LittleBit Pythia-14M, now with EVERYTHING on the RX 640:
embedding lookup, layer norms, rotary, KV cache, attention, GELU, residual adds,
LittleBit linears and the output head all run as GPU jobs. Per token the CPU only
queues the jobs and reads the logits back once (vs ~24 CPU<->GPU round trips before).

Checks: perplexity must match PyTorch on the same trained model; speed vs the old
hybrid engine (littlebit_run_rx640.py).

usage: python littlebit_run_rx640_gpu.py [bpw ...]      default: 2.0 1.0 0.7
"""
import os, sys, math, time
import numpy as np
import pyopencl as cl

HERE = os.path.dirname(os.path.abspath(__file__))
_argv = sys.argv[1:]; sys.argv = sys.argv[:1]          # the reused file reads sys.argv itself
src = open(os.path.join(HERE, "littlebit_run_rx640.py"), encoding="utf-8-sig").read() \
    .split("# ------------------------------------------------------------------ run")[0]
N = {"__name__": "hybrid", "__file__": os.path.join(HERE, "littlebit_run_rx640.py")}; exec(src, N)                # loads model/config/data, old Engine, export code
BPWS = [float(b) for b in _argv] or [2.0, 1.0, 0.7]
G = N["G"]; ctx, q = G["ctx"], G["q"]
D, NH, HD, ROT, NL, EPS = N["D"], N["NH"], N["HD"], N["ROT"], N["NL"], N["EPS"]
MAXT = 1024
assert D == 128 and HD <= 64

SRC = r"""
#define MAXT %d
__kernel void embed(__global const float* E, int token, __global float* x, int D) {
    const int i = get_global_id(0); if (i < D) x[i] = E[(size_t)token * D + i];
}
/* one work-group of D threads: y1 = LN(x; w1,b1), y2 = LN(x; w2,b2) */
__kernel void ln2(__global const float* x, __global const float* w1, __global const float* b1, __global float* y1,
                  __global const float* w2, __global const float* b2, __global float* y2, int D, float eps) {
    const int i = get_local_id(0); __local float red[256];
    const float v = x[i];
    red[i] = v; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = D / 2; s > 0; s >>= 1) { if (i < s) red[i] += red[i + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    const float mu = red[0] / D; barrier(CLK_LOCAL_MEM_FENCE);
    red[i] = (v - mu) * (v - mu); barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = D / 2; s > 0; s >>= 1) { if (i < s) red[i] += red[i + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    const float n = (v - mu) * rsqrt(red[0] / D + eps);
    y1[i] = n * w1[i] + b1[i]; y2[i] = n * w2[i] + b2[i];
}
/* qkv bias + rotary on q,k + write k,v into this layer's cache at position pos */
__kernel void qkv_post(__global const float* qkv, __global const float* bias, __global float* qout,
                       __global float* Kc, __global float* Vc, int pos, int HD, int ROT,
                       __global const float* cosT, __global const float* sinT) {
    const int i = get_global_id(0), h = i / HD, d = i %% HD, base = h * 3 * HD;
    float qv = qkv[base + d] + bias[base + d];
    float kv = qkv[base + HD + d] + bias[base + HD + d];
    const float vv = qkv[base + 2 * HD + d] + bias[base + 2 * HD + d];
    if (d < ROT) {
        const int hr = ROT / 2, pd = d < hr ? d + hr : d - hr;
        const float sg = d < hr ? -1.0f : 1.0f, c = cosT[pos * ROT + d], s = sinT[pos * ROT + d];
        const float qp = qkv[base + pd] + bias[base + pd], kp = qkv[base + HD + pd] + bias[base + HD + pd];
        qv = qv * c + sg * qp * s; kv = kv * c + sg * kp * s;
    }
    qout[i] = qv;
    const size_t ci = ((size_t)h * MAXT + pos) * HD + d;
    Kc[ci] = kv; Vc[ci] = vv;
}
/* one work-group (64 threads) per head: softmax(q K^T * scale) V over positions 0..T-1 */
__kernel void attn(__global const float* qv, __global const float* Kc, __global const float* Vc,
                   __global float* out, int T, int HD, float scale) {
    const int h = get_group_id(0), lid = get_local_id(0);
    __local float p[MAXT]; __local float red[64];
    __global const float* qh = qv + h * HD;
    float mx = -1e30f;
    for (int t = lid; t < T; t += 64) {
        __global const float* kr = Kc + ((size_t)h * MAXT + t) * HD;
        float s = 0.0f; for (int d = 0; d < HD; d++) s += qh[d] * kr[d];
        s *= scale; p[t] = s; mx = fmax(mx, s);
    }
    red[lid] = mx; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) { if (lid < s) red[lid] = fmax(red[lid], red[lid + s]); barrier(CLK_LOCAL_MEM_FENCE); }
    mx = red[0]; barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0.0f;
    for (int t = lid; t < T; t += 64) { const float e = exp(p[t] - mx); p[t] = e; sum += e; }
    red[lid] = sum; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) { if (lid < s) red[lid] += red[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    sum = red[0];
    for (int d = lid; d < HD; d += 64) {
        float acc = 0.0f;
        for (int t = 0; t < T; t++) acc += p[t] * Vc[((size_t)h * MAXT + t) * HD + d];
        out[h * HD + d] = acc / sum;
    }
}
__kernel void gelu_bias(__global float* u, __global const float* b, int n) {
    const int i = get_global_id(0);
    if (i < n) { const float v = u[i] + b[i]; u[i] = 0.5f * v * (1.0f + erf(v * 0.70710678f)); }
}
__kernel void residual(__global float* x, __global const float* a, __global const float* bo,
                       __global const float* m, __global const float* bd, int n) {
    const int i = get_global_id(0); if (i < n) x[i] += a[i] + bo[i] + m[i] + bd[i];
}
""" % MAXT

prg0 = cl.Program(ctx, SRC).build()       # exact math (no fast-relaxed) for the non-linear parts
K = {n: cl.Kernel(prg0, n) for n in ("embed", "ln2", "qkv_post", "attn", "gelu_bias", "residual")}
ro, rw, read = G["ro"], G["rw"], G["read"]

class GpuEngine:
    def __init__(self, sd):
        f = lambda k: ro(sd[k].numpy().astype(np.float32))
        self.layers = []
        for i in range(NL):
            pre = f"gpt_neox.layers.{i}"
            L = {k: N["export_linear"](sd, f"{pre}.{s}") for k, s in
                 [("qkv", "attention.query_key_value"), ("o", "attention.dense"),
                  ("up", "mlp.dense_h_to_4h"), ("down", "mlp.dense_4h_to_h")]}
            L = {k: (g, ro(b.astype(np.float32))) for k, (g, b) in L.items()}
            L["ln1"] = (f(f"{pre}.input_layernorm.weight"), f(f"{pre}.input_layernorm.bias"))
            L["ln2"] = (f(f"{pre}.post_attention_layernorm.weight"), f(f"{pre}.post_attention_layernorm.bias"))
            L["K"], L["V"] = rw(NH * MAXT * HD), rw(NH * MAXT * HD)
            self.layers.append(L)
        self.E = f("gpt_neox.embed_in.weight")
        self.lnf = (f("gpt_neox.final_layer_norm.weight"), f("gpt_neox.final_layer_norm.bias"))
        Wh = sd["embed_out.weight"].numpy().astype(np.float16)
        self.Vocab = Wh.shape[0]; self.head = G["DenseGroup"]([self.Vocab], D, W=Wh)
        inv = 1.0 / (N["BASE_ROPE"] ** (np.arange(0, ROT, 2, dtype=np.float64) / ROT))
        ang = np.outer(np.arange(MAXT), inv); ang = np.concatenate([ang, ang], 1)
        self.cos, self.sin = ro(np.cos(ang).astype(np.float32)), ro(np.sin(ang).astype(np.float32))
        self.x, self.a1, self.a2 = rw(D), rw(D), rw(D)
        self.qkv, self.qb, self.att, self.o = rw(3 * D), rw(D), rw(D), rw(D)
        self.u, self.m, self.logits = rw(4 * D), rw(D), rw(self.Vocab)
        self.dummy = rw(D)
        self.scale = np.float32(1 / math.sqrt(HD))

    def step(self, token, pos):
        i32 = np.int32
        K["embed"](q, (D,), None, self.E, i32(token), self.x, i32(D))
        for L in self.layers:
            K["ln2"](q, (D,), (D,), self.x, *L["ln1"], self.a1, *L["ln2"], self.a2, i32(D), np.float32(EPS))
            L["qkv"][0](self.a1, 0, self.qkv, 0)
            K["qkv_post"](q, (D,), None, self.qkv, L["qkv"][1], self.qb, L["K"], L["V"], i32(pos), i32(HD), i32(ROT),
                          self.cos, self.sin)
            K["attn"](q, (NH * 64,), (64,), self.qb, L["K"], L["V"], self.att, i32(pos + 1), i32(HD), self.scale)
            L["o"][0](self.att, 0, self.o, 0)
            L["up"][0](self.a2, 0, self.u, 0)
            K["gelu_bias"](q, (4 * D,), None, self.u, L["up"][1], i32(4 * D))
            L["down"][0](self.u, 0, self.m, 0)
            K["residual"](q, (D,), None, self.x, self.o, L["o"][1], self.m, L["down"][1], i32(D))
        K["ln2"](q, (D,), (D,), self.x, *self.lnf, self.a1, *self.lnf, self.dummy, i32(D), np.float32(EPS))
        self.head(self.a1, 0, self.logits, 0)
        return read(self.logits, self.Vocab)        # the only GPU -> CPU transfer per token

    def ppl(self):
        nll, n = 0.0, 0
        for seq in N["eval_ids"].numpy():
            for pos in range(len(seq) - 1):           # new sequence = positions restart at 0 (cache overwritten)
                lg = self.step(int(seq[pos]), pos).astype(np.float64)
                nll += np.log(np.exp(lg - lg.max()).sum()) + lg.max() - lg[seq[pos + 1]]; n += 1
        return math.exp(nll / n)

    def generate(self, prompt, n_new, temperature=0.8, seed=0):
        tok = N["tok"]; rs = np.random.default_rng(seed); ids = tok(prompt).input_ids
        for pos, t in enumerate(ids[:-1]): self.step(t, pos)
        out, t0 = list(ids), time.perf_counter()
        for _ in range(n_new):
            lg = self.step(out[-1], len(out) - 1) / temperature
            p = np.exp(lg - lg.max()); p /= p.sum(); out.append(int(rs.choice(len(p), p=p)))
        return tok.decode(out[len(ids):]), n_new / (time.perf_counter() - t0)

# ------------------------------------------------------------------ main
PROMPT = "The history of the city began in the"
nseq, seqlen = N["eval_ids"].shape
print(f"RX 640 (gfx804), everything on GPU | eval {nseq}x{seqlen} WikiText-2 test tokens\n")
for bpw in BPWS:
    student, sd = N["load_student"](os.path.join(HERE, f"pythia14m_littlebit_{bpw}bpw.pt"))
    eng = GpuEngine(sd)
    t0 = time.time(); gp = eng.ppl(); te = time.time() - t0
    tp = N["torch_ppl"](student)
    old = N["Engine"](sd); _, old_tps = old.generate(PROMPT, 60); del old
    txt, tps = eng.generate(PROMPT, 60)
    print(f"=== trained LittleBit {bpw} BPW ===")
    print(f"  perplexity  PyTorch (CPU): {tp:8.2f}   RX 640 all-GPU engine: {gp:8.2f}   "
          f"(diff {abs(gp - tp) / tp * 100:.3f}%)")
    print(f"  speed: all-GPU {tps:6.0f} tok/s  vs  old hybrid {old_tps:4.0f} tok/s  -> {tps / old_tps:4.1f}x faster"
          f"  | perplexity pass: {nseq * (seqlen - 1) / te:.0f} tok/s")
    print(f"  sample: {PROMPT}{txt!r}\n", flush=True)
    del eng, student
