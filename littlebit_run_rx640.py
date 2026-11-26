"""
Run the TRAINED LittleBit Pythia-14M models on the RX 640.

1. Export: trained latent U, V -> sign bits packed 32 per uint32, scales h, g, l kept as floats.
2. Engine (token by token, with a KV cache):
     RX 640 (OpenCL): every linear layer via the 1-bit LittleBit kernels + the output head (FP16)
     CPU (numpy):     embedding lookup, layer norms, rotary, attention over the KV cache, GELU
   (the model is only 128 wide, so the small parts are not worth GPU jobs)
3. Check: perplexity from the GPU engine must match PyTorch running the same trained model.
4. Generate text and time it.

usage: python littlebit_run_rx640.py [bpw ...]      default: 2.0 1.0 0.7
"""
import os, sys, math, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import pyopencl as cl
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "EleutherAI/pythia-14m"
BPWS = [float(b) for b in sys.argv[1:]] or [2.0, 1.0, 0.7]
EVAL_SEQS, SEQ = 6, 512

os.environ["LB_DEVICE"] = "gfx804"
lib = open(os.path.join(HERE, "littlebit_rx640.py"), encoding="utf-8-sig").read() \
    .split("# ------------------------------------------------------------------ main")[0]
G = {"__name__": "lbgpu"}; exec(lib, G)
q, LBGroup, DenseGroup, read = G["q"], G["LBGroup"], G["DenseGroup"], G["read"]
def upload(buf, arr): cl.enqueue_copy(q, buf, np.ascontiguousarray(arr, np.float32))

tok = AutoTokenizer.from_pretrained(MODEL)
base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
cfg = base.config
assert cfg.use_parallel_residual and cfg.hidden_act == "gelu", "engine assumes Pythia's parallel residual + GELU"
D, NH, NL = cfg.hidden_size, cfg.num_attention_heads, cfg.num_hidden_layers
_rp = getattr(cfg, "rope_parameters", None) or {}
HD = D // NH; EPS = cfg.layer_norm_eps
ROT = int(HD * (_rp.get("partial_rotary_factor") or getattr(cfg, "rotary_pct", 0.25)))
BASE_ROPE = _rp.get("rope_theta") or getattr(cfg, "rotary_emb_base", 10000)

from huggingface_hub import hf_hub_download
import pandas as pd
text = "\n\n".join(pd.read_parquet(hf_hub_download("Salesforce/wikitext",
        "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset"))["text"])
eval_ids = tok(text, return_tensors="pt").input_ids[0][: EVAL_SEQS * SEQ].view(EVAL_SEQS, SEQ)

# ------------------------------------------------------------------ PyTorch reference of the trained student
class SignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return torch.where(x >= 0, 1.0, -1.0).to(x.dtype)
    @staticmethod
    def backward(ctx, g): return g

class LittleBitLinear(nn.Module):
    def __init__(self, dout, din, r):
        super().__init__()
        self.paths = nn.ModuleList()
        for _ in range(2):
            p = nn.Module()
            p.U, p.V = nn.Parameter(torch.zeros(dout, r)), nn.Parameter(torch.zeros(din, r))
            p.h, p.g, p.l = nn.Parameter(torch.zeros(dout)), nn.Parameter(torch.zeros(din)), nn.Parameter(torch.zeros(r))
            self.paths.append(p)
        self.bias = nn.Parameter(torch.zeros(dout))
    def forward(self, x):
        W = sum((p.h[:, None] * SignSTE.apply(p.U) * p.l) @ (SignSTE.apply(p.V) * p.g[:, None]).T for p in self.paths)
        return F.linear(x, W, self.bias)

def load_student(path):
    sd = torch.load(path, map_location="cpu")
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    for name, mod in list(m.named_modules()):
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}"
            if isinstance(child, nn.Linear) and ".layers." in full:
                dout, r = sd[f"{full}.paths.0.U"].shape
                setattr(mod, cname, LittleBitLinear(dout, child.in_features, r))
    m.load_state_dict(sd); m.eval()
    return m, sd

@torch.no_grad()
def torch_ppl(m):
    return math.exp(m(eval_ids, labels=eval_ids).loss.item())

# ------------------------------------------------------------------ export to bits
def pack_rows(M):                  # (rows, n) float, n % 32 == 0 -> (rows, n/32) uint32, bit b = sign of element w*32+b
    bits = (M >= 0).astype(np.uint64).reshape(M.shape[0], -1, 32)
    return (bits << np.arange(32, dtype=np.uint64)).sum(-1).astype(np.uint32)

def export_linear(sd, prefix):
    paths = []
    for i in range(2):
        P = {k: sd[f"{prefix}.paths.{i}.{k}"].numpy().astype(np.float32) for k in "UVhgl"}
        U, V = P["U"], P["V"]; dout, r = U.shape; din = V.shape[0]
        nw_r = (r + 31) // 32
        Upad = np.concatenate([U, np.ones((dout, nw_r * 32 - r), np.float32)], 1)
        paths.append(dict(dout=dout, din=din, r=r, nw_r=nw_r, Vp=pack_rows(V.T.copy()),
                          UpT=pack_rows(Upad).T.copy(), h=P["h"], g=P["g"], l=P["l"]))
    return LBGroup([paths[0]["dout"]], paths[0]["din"], paths=paths), sd[f"{prefix}.bias"].numpy()

# ------------------------------------------------------------------ the engine
class Engine:
    def __init__(self, sd):
        self.layers = []
        g = lambda k: sd[k].numpy().astype(np.float32)
        self.bytes_bits = 0
        for i in range(NL):
            pre = f"gpt_neox.layers.{i}"
            L = {}
            for key, sub in [("qkv", "attention.query_key_value"), ("o", "attention.dense"),
                             ("up", "mlp.dense_h_to_4h"), ("down", "mlp.dense_4h_to_h")]:
                L[key] = export_linear(sd, f"{pre}.{sub}"); self.bytes_bits += L[key][0].nbytes
            L["ln1"] = (g(f"{pre}.input_layernorm.weight"), g(f"{pre}.input_layernorm.bias"))
            L["ln2"] = (g(f"{pre}.post_attention_layernorm.weight"), g(f"{pre}.post_attention_layernorm.bias"))
            self.layers.append(L)
        self.emb = g("gpt_neox.embed_in.weight")
        self.lnf = (g("gpt_neox.final_layer_norm.weight"), g("gpt_neox.final_layer_norm.bias"))
        Wh = sd["embed_out.weight"].numpy().astype(np.float16)
        self.V = Wh.shape[0]; self.head = DenseGroup([self.V], D, W=Wh)
        self.bytes_head = Wh.nbytes
        mk = lambda n: G["rw"](n)
        self.xin = {D: mk(D), 4 * D: mk(4 * D)}
        self.yout = {n: mk(n) for n in (3 * D, D, 4 * D)}
        self.logits = mk(self.V)
        inv = 1.0 / (BASE_ROPE ** (np.arange(0, ROT, 2, dtype=np.float64) / ROT))
        ang = np.outer(np.arange(4096), inv); ang = np.concatenate([ang, ang], 1)
        self.cos, self.sin = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)

    def lin(self, layer, x, dout):
        grp, bias = layer
        upload(self.xin[x.shape[0]], x)
        grp(self.xin[x.shape[0]], 0, self.yout[dout], 0)
        return read(self.yout[dout], dout) + bias

    @staticmethod
    def ln(x, wb):
        mu = x.mean(); var = ((x - mu) ** 2).mean()
        return (x - mu) / np.sqrt(var + EPS) * wb[0] + wb[1]

    def rope(self, x, pos):            # x (NH, HD), rotate the first ROT dims
        r, p = x[:, :ROT], x[:, ROT:]
        half = np.concatenate([-r[:, ROT // 2:], r[:, :ROT // 2]], 1)
        return np.concatenate([r * self.cos[pos] + half * self.sin[pos], p], 1)

    def step(self, token, pos, cache):
        x = self.emb[token].copy()
        for li, L in enumerate(self.layers):
            qkv = self.lin(L["qkv"], self.ln(x, L["ln1"]), 3 * D).reshape(NH, 3 * HD)
            qh, kh, vh = self.rope(qkv[:, :HD], pos), self.rope(qkv[:, HD:2 * HD], pos), qkv[:, 2 * HD:]
            K, Vc = cache[li]; K.append(kh); Vc.append(vh)
            Ks, Vs = np.stack(K, 1), np.stack(Vc, 1)                       # (NH, T, HD)
            s = np.einsum("hd,htd->ht", qh, Ks) / math.sqrt(HD)
            s = np.exp(s - s.max(1, keepdims=True)); s /= s.sum(1, keepdims=True)
            att = np.einsum("ht,htd->hd", s, Vs).reshape(D)
            a = self.lin(L["o"], att, D)
            u = self.lin(L["up"], self.ln(x, L["ln2"]), 4 * D)
            u = (0.5 * u * (1 + torch.erf(torch.from_numpy(u) / math.sqrt(2)).numpy())).astype(np.float32)   # exact GELU
            m = self.lin(L["down"], u, D)
            x = x + a + m
        h = self.ln(x, self.lnf)
        upload(self.xin[D], h); self.head(self.xin[D], 0, self.logits, 0)
        return read(self.logits, self.V)

    def new_cache(self): return [([], []) for _ in range(NL)]

    def ppl(self):
        nll, n = 0.0, 0
        for seq in eval_ids.numpy():
            cache = self.new_cache()
            for pos in range(SEQ - 1):
                lg = self.step(int(seq[pos]), pos, cache).astype(np.float64)
                nll += np.log(np.exp(lg - lg.max()).sum()) + lg.max() - lg[seq[pos + 1]]; n += 1
        return math.exp(nll / n)

    def generate(self, prompt, n_new, temperature=0.8, seed=0):
        rs = np.random.default_rng(seed)
        ids = tok(prompt).input_ids; cache = self.new_cache()
        for pos, t in enumerate(ids[:-1]): self.step(t, pos, cache)
        out, t0 = list(ids), time.perf_counter()
        for _ in range(n_new):
            lg = self.step(out[-1], len(out) - 1, cache) / temperature
            p = np.exp(lg - lg.max()); p /= p.sum()
            out.append(int(rs.choice(len(p), p=p)))
        return tok.decode(out[len(ids):]), n_new / (time.perf_counter() - t0)

@torch.no_grad()
def torch_generate(m, prompt, n_new, temperature=0.8, seed=0):
    rs = np.random.default_rng(seed); ids = tok(prompt).input_ids
    for _ in range(n_new):
        lg = m(torch.tensor([ids])).logits[0, -1].numpy().astype(np.float64) / temperature
        p = np.exp(lg - lg.max()); p /= p.sum(); ids.append(int(rs.choice(len(p), p=p)))
    return tok.decode(ids[-n_new:])

# ------------------------------------------------------------------ run
PROMPT = "The history of the city began in the"
print(f"device: RX 640 (gfx804) | eval: {EVAL_SEQS}x{SEQ} WikiText-2 test tokens\n")
print(f"original FP32 Pythia-14M (PyTorch): perplexity {torch_ppl(base):.2f}")
print(f"  sample: {PROMPT}{torch_generate(base, PROMPT, 30)!r}\n")
for bpw in BPWS:
    path = os.path.join(HERE, f"pythia14m_littlebit_{bpw}bpw.pt")
    student, sd = load_student(path)
    eng = Engine(sd)
    t0 = time.time(); gp = eng.ppl(); te = time.time() - t0
    print(f"=== trained LittleBit {bpw} BPW ===")
    fp32_kb = sum(4 * m.weight.numel() for n_, m in base.named_modules()
                  if isinstance(m, nn.Linear) and ".layers." in n_) / 1024
    print(f"  linear layers as bits on GPU: {eng.bytes_bits / 1024:.0f} KB  (FP32: {fp32_kb:.0f} KB)"
          f" | output head FP16: {eng.bytes_head / 2**20:.1f} MB")
    print(f"  perplexity  PyTorch (CPU): {torch_ppl(student):8.2f}   RX 640 engine: {gp:8.2f}   "
          f"({EVAL_SEQS * (SEQ - 1)} tokens one at a time in {te:.0f}s = {EVAL_SEQS * (SEQ - 1) / te:.0f} tok/s)")
    txt, tps = eng.generate(PROMPT, 30)
    print(f"  sample (RX 640, {tps:.0f} tok/s): {PROMPT}{txt!r}\n", flush=True)
    del eng, student
