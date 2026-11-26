"""
LittleBit-style sub-1-bit compression demo on GPT-2 (124M), CPU only.

Idea (Samsung Research, arXiv 2506.13771):
    W  ~=  diag(h) . sign(U) . diag(l) . sign(V)^T . diag(g)     (primary path)
         + the same structure again on the residual               (residual path)
U, V are low-rank latent factors stored as +-1 bits; h, g, l are small FP16 scale vectors.
Init = "Dual-SVID": SVD -> take signs -> rank-1 SVD of the magnitudes gives the scales.

What this script does NOT do: the paper's full quantization-aware training of the whole
model. Here we only do a quick per-layer tune (a few hundred Adam steps per matrix, using
real GPT-2 activations), so absolute numbers are much worse than the paper's.

Compared at the SAME bit budget per matrix:
  * fp16 low-rank SVD     (the obvious alternative: keep a few full-precision ranks)
  * LittleBit init only   (Dual-SVID, no tuning)
  * LittleBit + tune      (Dual-SVID + short per-layer optimisation with straight-through sign)
Plus a naive 1-bit baseline (sign(W) * per-row scale) at 1.0 BPW.
"""
import math, time, sys
import torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
MODEL = "EleutherAI/pythia-14m"   # ~55 MB download

torch.manual_seed(0)
torch.set_num_threads(max(1, torch.get_num_threads()))
BPWS = [float(x) for x in (sys.argv[1].split(",") if len(sys.argv) > 1 else ["2.0", "1.0", "0.7"])]
TUNE_STEPS = 200

# ---------------------------------------------------------------- data
def load_text():
    try:
        from huggingface_hub import hf_hub_download
        import pandas as pd
        p = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
        return "\n\n".join(pd.read_parquet(p)["text"]), "WikiText-2 test"
    except Exception as e:
        print("(could not get WikiText-2, using built-in text:", type(e).__name__, ")")
        base = ("The history of computing is a story of steadily shrinking machines and steadily growing ambitions. "
                "Early computers filled entire rooms and consumed enormous amounts of power, yet they could perform "
                "only a few thousand operations per second. Over the following decades, transistors replaced vacuum "
                "tubes, integrated circuits replaced discrete components, and the personal computer arrived in homes "
                "and offices around the world. ")
        return base * 40, "built-in text"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
text, text_name = load_text()
ids = tok(text, return_tensors="pt").input_ids[0]
SEQ = 512
calib = ids[: 4 * SEQ].view(4, SEQ)                    # calibration (first 2k tokens)
evalids = ids[4 * SEQ: 4 * SEQ + 24 * SEQ]             # evaluation (next ~12k tokens, disjoint)

@torch.no_grad()
def ppl(m):
    n = evalids.numel() // SEQ
    x = evalids[: n * SEQ].view(n, SEQ)
    nll = 0.0
    for i in range(0, n, 4):
        out = m(x[i:i + 4], labels=x[i:i + 4])
        nll += out.loss.item() * x[i:i + 4].shape[0]
    return math.exp(nll / n)

# ---------------------------------------------------------------- collect real activations per linear layer
linears = []   # (name, module) for the nn.Linear layers inside the transformer blocks
for name, mod in model.named_modules():
    if isinstance(mod, torch.nn.Linear) and ".layers." in name:
        linears.append((name, mod))
acts = {}
def hook(name):
    def f(mod, inp, out):
        x = inp[0].reshape(-1, inp[0].shape[-1])
        acts[name] = x[torch.randperm(x.shape[0])[:512]].detach()
    return f
hs = [m.register_forward_hook(hook(n)) for n, m in linears]
with torch.no_grad():
    model(calib)
for h in hs: h.remove()

# ---------------------------------------------------------------- bit accounting
def littlebit_rank(dout, din, bpw):
    """rank per path so that 2 paths x (binary U,V + fp16 h,g,l) fit the budget."""
    budget = bpw * dout * din
    per_path = budget / 2
    r = (per_path - 16 * (dout + din)) / (dout + din + 16)
    return max(1, int(r))

def fp16_lowrank_rank(dout, din, bpw):
    return max(1, int(bpw * dout * din / (16 * (dout + din))))

def actual_bpw(dout, din, r):
    return 2 * (r * (dout + din) + 16 * (dout + din + r)) / (dout * din)

# ---------------------------------------------------------------- LittleBit path
def dual_svid(W, r):
    """W (dout x din) -> (U, V, h, g, l) with W ~= diag(h) sign(U) diag(l) sign(V)^T diag(g)."""
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    s = S[:r].sqrt()
    Up, Vp = U[:, :r] * s, Vh[:r].T * s                     # dout x r, din x r
    def rank1(M):                                           # |M| ~= a b^T
        u, sv, vh = torch.linalg.svd(M.abs(), full_matrices=False)
        a, b = u[:, 0] * sv[0].sqrt(), vh[0] * sv[0].sqrt()
        if a.sum() < 0: a, b = -a, -b
        return a, b
    h, lu = rank1(Up)
    g, lv = rank1(Vp)
    return [Up.clone(), Vp.clone(), h, g, lu * lv]

def sign_ste(x):
    return x + (torch.sign(x) + (x == 0).float() - x).detach()  # forward: +-1, backward: identity

def recon(p, ste=False):
    U, V, h, g, l = p
    sU, sV = (sign_ste(U), sign_ste(V)) if ste else (torch.sign(U), torch.sign(V))
    return (h[:, None] * sU * l) @ (sV * g[:, None]).T

def littlebit(W, r, X=None, steps=0):
    pri = dual_svid(W, r)
    res = dual_svid(W - recon(pri), r)
    if steps and X is not None:
        params = [t.requires_grad_() for t in pri + res]
        opt = torch.optim.Adam(params, lr=1e-3)
        Y = X @ W.T
        for _ in range(steps):
            What = recon(pri, ste=True) + recon(res, ste=True)
            loss = F.mse_loss(X @ What.T, Y)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (recon(pri) + recon(res)).detach()

def fp16_lowrank(W, r):
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    return ((U[:, :r] * S[:r]).half().float() @ Vh[:r].half().float())

def naive_1bit(W):
    return torch.sign(W) * W.abs().mean(dim=1, keepdim=True)

# ---------------------------------------------------------------- run
orig = {n: m.weight.data.clone() for n, m in linears}   # nn.Linear weight is (dout, din)
def apply(fn):
    for n, m in linears:
        m.weight.data = fn(n, orig[n]).contiguous()
def restore():
    for n, m in linears: m.weight.data = orig[n].clone()

def rel_err(fn):
    errs = []
    for n, _ in linears:
        W = orig[n]; X = acts[n]
        errs.append(((X @ (fn(n, W) - W).T).norm() / (X @ W.T).norm()).item())
    return sum(errs) / len(errs)

print(f"\n{MODEL} on CPU, eval = {text_name}, {evalids.numel()} tokens")
print(f"Compressing the {len(linears)} linear layers inside the transformer blocks "
      f"(embeddings/LM head stay FP32, as in most quantization papers).\n")
t0 = time.time()
base = ppl(model)
print(f"{'method':38s} {'BPW':>5s}  {'rank':>10s}  {'act. rel err':>12s}  {'perplexity':>10s}")
print(f"{'FP32 original':38s} {'32':>5s}  {'-':>10s}  {'0':>12s}  {base:10.2f}")

cache = {}
def run(label, bpw_label, rank_label, fn):
    W_new = {n: fn(n, orig[n]) for n, _ in linears}
    cache_fn = lambda n, W: W_new[n]
    err = rel_err(cache_fn)
    apply(cache_fn); p = ppl(model); restore()
    print(f"{label:38s} {bpw_label:>5s}  {rank_label:>10s}  {err:12.3f}  {p:10.2f}", flush=True)

run("naive 1-bit (sign(W) x row scale)", "1.0", "-", lambda n, W: naive_1bit(W))
for bpw in BPWS:
    eg = orig[linears[0][0]].shape
    rl = littlebit_rank(eg[0], eg[1], bpw); rf = fp16_lowrank_rank(eg[0], eg[1], bpw)
    print(f"--- budget {bpw} bits/weight  (e.g. {eg[0]}x{eg[1]} qkv: LittleBit rank {rl}x2 paths, "
          f"fp16 low-rank rank {rf}; LittleBit real BPW {actual_bpw(eg[0], eg[1], rl):.3f})")
    run("  fp16 low-rank SVD (same bits)", str(bpw), "fp16",
        lambda n, W: fp16_lowrank(W, fp16_lowrank_rank(*W.shape, bpw)))
    tot = sum(m.weight.numel() for _, m in linears)
    real = sum(actual_bpw(*orig[n].shape, littlebit_rank(*orig[n].shape, bpw)) * orig[n].numel() for n, _ in linears) / tot
    print(f"    (LittleBit real BPW over all layers after rank>=1 rounding: {real:.2f})")
    run("  LittleBit, Dual-SVID init only", str(bpw), "binary",
        lambda n, W: littlebit(W, littlebit_rank(*W.shape, bpw)))
    run(f"  LittleBit + {TUNE_STEPS}-step per-layer tune", str(bpw), "binary",
        lambda n, W: littlebit(W, littlebit_rank(*W.shape, bpw), acts[n], TUNE_STEPS))

fp32_mb = sum(W.numel() for W in orig.values()) * 4 / 2**20
print(f"\nThose {len(linears)} matrices: {fp32_mb:.0f} MB in FP32 -> "
      + ", ".join(f"{b} BPW ~ {fp32_mb * b / 32:.1f} MB" for b in BPWS))
print(f"done in {time.time() - t0:.0f}s")
