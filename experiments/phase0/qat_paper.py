"""
QAT following the paper's recipe (arXiv 2506.13771v5, Sec. 4.1 / App. G), configurable for ablations.

  student : Pythia-14M with LittleBit linears (Dual-SVID init, optional residual path)
  teacher : original FP32 Pythia-14M
  loss    : KL(out) + lambda * MSE(hidden states of every block)       (Eq. 11, lambda = 10)
  sign    : SmoothSign (tanh(100x) gradient) or STE                     (Sec. 4.1, App. B.2)
  optim   : Adam(0.9, 0.999), cosine decay with warm-up                 (Sec. 4.1)

Not reproduced (too big for a laptop): 1B training tokens, 2048-token sequences, C4 data.

usage: python qat_paper.py --tag NAME [--bpw 1.0] [--steps 500] [--lr 2.4e-4] [--sign smooth|ste]
                           [--lam 10] [--residual 1|0] [--warmup 0.02]
Appends one JSON line per run to phase0_results.jsonl.
"""
import argparse, json, math, os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
import lb_core as lb

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--bpw", type=float, default=1.0)
ap.add_argument("--steps", type=int, default=500)
ap.add_argument("--lr", type=float, default=2.4e-4)
ap.add_argument("--sign", choices=["smooth", "ste"], default="smooth")
ap.add_argument("--lam", type=float, default=10.0)
ap.add_argument("--residual", type=int, default=1)
ap.add_argument("--warmup", type=float, default=0.02)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--seq", type=int, default=128)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

torch.manual_seed(a.seed)
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "EleutherAI/pythia-14m"
EVAL_SEQ, EVAL_TOKENS = 512, 40 * 512

def wikitext(split):
    from huggingface_hub import hf_hub_download
    import pandas as pd
    p = hf_hub_download("Salesforce/wikitext", f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet", repo_type="dataset")
    return "\n\n".join(pd.read_parquet(p)["text"])

tok = AutoTokenizer.from_pretrained(MODEL)
train_ids = tok(wikitext("train"), return_tensors="pt").input_ids[0]
eval_ids = tok(wikitext("test"), return_tensors="pt").input_ids[0][:EVAL_TOKENS]

def batch():
    ix = torch.randint(0, train_ids.numel() - a.seq - 1, (a.batch,))
    return torch.stack([train_ids[i:i + a.seq] for i in ix])

@torch.no_grad()
def ppl(m):
    m.eval(); x = eval_ids.view(-1, EVAL_SEQ); nll = 0.0
    for i in range(0, x.shape[0], 8):
        nll += m(x[i:i + 8], labels=x[i:i + 8]).loss.item() * x[i:i + 8].shape[0]
    m.train(); return math.exp(nll / x.shape[0])

teacher = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
for p in teacher.parameters(): p.requires_grad_(False)
student = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
real_bpw = lb.convert(student, a.bpw, residual=bool(a.residual), sign=a.sign)
lats = torch.cat([p.flatten() for n, p in student.named_parameters() if n.endswith(".U") or n.endswith(".V")])
near0 = (lats.abs() < 0.03).float().mean().item()      # where tanh(100x) still gives a usable gradient

p_fp, p_init = ppl(teacher), ppl(student)
print(f"[{a.tag}] bpw {a.bpw} (real {real_bpw:.3f}) sign={a.sign} lam={a.lam} residual={a.residual} lr={a.lr} "
      f"warmup={a.warmup} | FP32 ppl {p_fp:.2f} | init ppl {p_init:.1f} | latents with |x|<0.03: {near0:.1%}", flush=True)

for n, p in student.named_parameters():                 # embeddings / head stay full precision and frozen
    p.requires_grad_(not ("embed_in" in n or "embed_out" in n))
params = [p for p in student.parameters() if p.requires_grad]
opt = torch.optim.Adam(params, lr=a.lr, betas=(0.9, 0.999))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lb.cosine_with_warmup(s, a.steps, a.warmup))

student.train(); t0 = time.time(); curve = []
for step in range(1, a.steps + 1):
    x = batch()
    with torch.no_grad(): t_out = teacher(x, output_hidden_states=a.lam > 0)
    s_out = student(x, output_hidden_states=a.lam > 0)
    loss, l_out, l_inter = lb.qat_loss(s_out, t_out, a.lam)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
    if step % (a.steps // 5) == 0:
        pp = ppl(student); curve.append((step, pp))
        print(f"  [{a.tag}] step {step:4d}  KL {l_out.item():.3f}  MSE {l_inter.item():.4f}  ppl {pp:8.2f}  "
              f"({time.time() - t0:.0f}s)", flush=True)

rec = dict(tag=a.tag, bpw=a.bpw, real_bpw=round(real_bpw, 4), sign=a.sign, lam=a.lam, residual=a.residual,
           lr=a.lr, warmup=a.warmup, steps=a.steps, tokens=a.steps * a.batch * a.seq, fp32_ppl=round(p_fp, 2),
           init_ppl=round(p_init, 1), final_ppl=round(curve[-1][1], 2), curve=[(s, round(p, 2)) for s, p in curve],
           seconds=round(time.time() - t0))
with open(os.path.join(HERE, "phase0_results.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")
print(f"[{a.tag}] FINAL ppl {rec['final_ppl']}  (init {rec['init_ppl']}, FP32 {rec['fp32_ppl']})", flush=True)
