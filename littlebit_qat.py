"""
LittleBit full recipe on Pythia-14M, CPU:  convert (Dual-SVID) -> retrain (QAT) -> measure.

Student = Pythia-14M with every linear layer in the transformer blocks replaced by
    W = sum over 2 paths of  diag(h) sign(U) diag(l) sign(V)^T diag(g)
Signs use a straight-through estimator: forward uses +-1, backward passes the gradient
through to the real-valued latent U, V (so the signs can flip while training).
Teacher = the original FP32 Pythia-14M (frozen). Loss = KL(teacher || student) on the
next-token distributions (knowledge distillation).
Embeddings / output head stay full precision (as in the paper); layer norms and biases train.

usage: python littlebit_qat.py [steps] [bpw,bpw,...]      default: 1500  2.0,1.0,0.7
"""
import math, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(0)
MODEL = "EleutherAI/pythia-14m"
STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
BPWS = [float(b) for b in (sys.argv[2].split(",") if len(sys.argv) > 2 else ["2.0", "1.0", "0.7"])]
SEQ, BATCH, LR = 128, 8, 1e-3
EVAL_SEQ, EVAL_TOKENS = 512, 40 * 512

# ------------------------------------------------------------------ data
def wikitext(split):
    from huggingface_hub import hf_hub_download
    import pandas as pd
    p = hf_hub_download("Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet", repo_type="dataset")
    return "\n\n".join(pd.read_parquet(p)["text"])

tok = AutoTokenizer.from_pretrained(MODEL)
test_ids = tok(wikitext("test"), return_tensors="pt").input_ids[0]
try:
    train_ids = tok(wikitext("train"), return_tensors="pt").input_ids[0]
    eval_ids, src = test_ids[:EVAL_TOKENS], "WikiText-2 train"
except Exception as e:      # no network: train on the first part of test, evaluate on the (disjoint) rest
    print("(train split unavailable, splitting test split:", type(e).__name__, ")")
    eval_ids, train_ids, src = test_ids[-EVAL_TOKENS:], test_ids[:-EVAL_TOKENS], "WikiText-2 test (first part)"
print(f"train tokens: {train_ids.numel():,} ({src}) | eval tokens: {eval_ids.numel():,} (WikiText-2 test)")

def batch():
    ix = torch.randint(0, train_ids.numel() - SEQ - 1, (BATCH,))
    return torch.stack([train_ids[i:i + SEQ] for i in ix])

@torch.no_grad()
def ppl(m):
    m.eval()
    x = eval_ids.view(-1, EVAL_SEQ); nll = 0.0
    for i in range(0, x.shape[0], 8):
        nll += m(x[i:i + 8], labels=x[i:i + 8]).loss.item() * x[i:i + 8].shape[0]
    return math.exp(nll / x.shape[0])

# ------------------------------------------------------------------ LittleBit layer
class SignSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return torch.where(x >= 0, 1.0, -1.0).to(x.dtype)
    @staticmethod
    def backward(ctx, g): return g

def rank_for(dout, din, bpw):
    return max(1, int((bpw * dout * din / 2 - 16 * (dout + din)) / (dout + din + 16)))

def real_bpw(dout, din, r):
    return 2 * (r * (dout + din) + 16 * (dout + din + r)) / (dout * din)

def dual_svid(W, r):
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    s = S[:r].sqrt()
    Up, Vp = U[:, :r] * s, Vh[:r].T * s
    def rank1(M):
        u, sv, vh = torch.linalg.svd(M.abs(), full_matrices=False)
        a, b = u[:, 0] * sv[0].sqrt(), vh[0] * sv[0].sqrt()
        return (-a, -b) if a.sum() < 0 else (a, b)
    h, lu = rank1(Up); g, lv = rank1(Vp)
    return Up, Vp, h, g, lu * lv

class LittleBitLinear(nn.Module):
    def __init__(self, lin, bpw):
        super().__init__()
        W = lin.weight.data.float()
        dout, din = W.shape
        self.r = rank_for(dout, din, bpw); self.shape = (dout, din)
        self.paths = nn.ModuleList()
        resid = W
        for _ in range(2):
            U, V, h, g, l = dual_svid(resid, self.r)
            p = nn.Module()
            p.U, p.V, p.h, p.g, p.l = (nn.Parameter(t.clone()) for t in (U, V, h, g, l))
            self.paths.append(p)
            with torch.no_grad():
                resid = resid - self.path_weight(p)
        self.bias = nn.Parameter(lin.bias.data.clone()) if lin.bias is not None else None
    @staticmethod
    def path_weight(p):
        return (p.h[:, None] * SignSTE.apply(p.U) * p.l) @ (SignSTE.apply(p.V) * p.g[:, None]).T
    def forward(self, x):
        W = sum(self.path_weight(p) for p in self.paths)
        return F.linear(x, W, self.bias)

def convert(model, bpw):
    bits = n = 0
    for name, mod in list(model.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and ".layers." in f"{name}.{cname}":
                lb = LittleBitLinear(child, bpw); setattr(mod, cname, lb)
                d_o, d_i = lb.shape; bits += real_bpw(d_o, d_i, lb.r) * d_o * d_i; n += d_o * d_i
    return bits / n

# ------------------------------------------------------------------ run
teacher = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
for p in teacher.parameters(): p.requires_grad_(False)
base = ppl(teacher)
print(f"original FP32 Pythia-14M perplexity: {base:.2f}\n")
summary = []
for bpw in BPWS:
    t0 = time.time()
    student = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    real = convert(student, bpw)
    p0 = ppl(student)
    print(f"=== {bpw} BPW (real {real:.2f} BPW on the linear layers) ===")
    print(f"  after conversion only:       perplexity {p0:12.2f}", flush=True)
    for n_, p in student.named_parameters():      # embeddings / head stay frozen full precision
        p.requires_grad_(not ("embed_in" in n_ or "embed_out" in n_))
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * s / STEPS)))
    student.train(); run = 0.0
    for step in range(1, STEPS + 1):
        x = batch()
        with torch.no_grad(): tl = teacher(x).logits
        sl = student(x).logits
        loss = F.kl_div(F.log_softmax(sl, -1), F.log_softmax(tl, -1), log_target=True, reduction="batchmean") / SEQ
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % (STEPS // 5) == 0 or step == STEPS:
            print(f"  step {step:5d}/{STEPS}  KL loss {run:.3f}  perplexity {ppl(student):10.2f}  "
                  f"({time.time() - t0:.0f}s)", flush=True); student.train()
    final = ppl(student)
    summary.append((bpw, real, p0, final))
    torch.save(student.state_dict(), f"pythia14m_littlebit_{bpw}bpw.pt")
    del student, opt

print(f"\nsummary (original FP32 = {base:.2f}, {STEPS} training steps of {BATCH}x{SEQ} tokens each):")
print(f"  {'BPW':>5s} {'real':>5s} {'converted only':>15s} {'after retrain':>14s}")
for bpw, real, p0, final in summary:
    print(f"  {bpw:5.2f} {real:5.2f} {p0:15.1f} {final:14.1f}")
