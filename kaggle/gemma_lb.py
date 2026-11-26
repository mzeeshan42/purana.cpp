"""
gemma_lb.py - LittleBit-2 QAT of Gemma 4 E2B (text decoder) on Kaggle T4s.

Algorithm pieces come unchanged from the official repo (github.com/SamsungLabs/LittleBit):
  LittleBitLinear (Dual-SVID + Joint-ITQ init = LittleBit-2, residual path, fp16-safe forward),
  SmoothSign, apply_littlebit_patch (every nn.Linear except lm_head), loss = KL(batchmean) + 10 * sum of
  per-layer hidden-state MSE, AdamW + cosine schedule, frozen embeddings / head.
Plumbing differs because of the T4 (no bf16, 15 GB) and Gemma 4's size:
  * text decoder only (vision/audio towers are never loaded)
  * the 2.35B-parameter per-layer embedding table (PLE) is a pure lookup -> kept once on the CPU and fed to
    both models as `per_layer_inputs` (identical for teacher and student, both frozen)
  * teacher on GPU 1 (fp16 or fp32, chosen by measurement), student on GPU 0 (fp32 master, fp16 autocast)
  * the 262k-vocab head + KL are computed in chunks with recomputation, so the full logits never exist
  * every training / eval window starts with <bos> (Gemma needs it)

modes:
  --mode smoke : teacher fp16-vs-fp32 check, then for each --bits: init PPL, --steps QAT steps, PPL, sample
  --mode train : one --bits value, --steps steps, periodic eval + checkpoint
  --tiny       : random tiny Gemma 4 on CPU, no download (local test of the whole pipeline)
"""
import argparse, copy, gc, json, math, os, sys, time


def str2bool(v):
    return str(v).lower() in ("1", "true", "t", "yes", "y")


ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="LittleBit")
ap.add_argument("--model_id", default="google/gemma-4-E2B-it")
ap.add_argument("--mode", default="smoke", choices=["smoke", "train"])
ap.add_argument("--bits", default="0.1,0.3")
ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--seqlen", type=int, default=1024)
ap.add_argument("--batch", default="1", help="one value, or one per --bits entry (e.g. 8,4)")
ap.add_argument("--accum", type=int, default=1)
ap.add_argument("--lr", type=float, default=8e-5)
ap.add_argument("--warmup", type=float, default=0.02)
ap.add_argument("--l2l", type=float, default=10.0)
ap.add_argument("--quant_func", default="SmoothSign")
ap.add_argument("--residual", type=str2bool, default=True)
ap.add_argument("--itq", type=str2bool, default=True, help="LittleBit-2 Joint-ITQ initialization")
ap.add_argument("--itq_iter", type=int, default=50)
ap.add_argument("--kv_factor", type=float, default=1.0)
ap.add_argument("--teacher_dtype", default="auto", choices=["auto", "fp16", "fp32"])
ap.add_argument("--dataset", default="wikitext2", choices=["wikitext2", "c4_wiki"])
ap.add_argument("--max_train_tokens", type=int, default=0, help="0 = whatever the dataset gives")
ap.add_argument("--eval_windows", type=int, default=8)
ap.add_argument("--eval_seqlen", type=int, default=2048)
ap.add_argument("--eval_every", type=int, default=0)
ap.add_argument("--kd_chunk", type=int, default=256)
ap.add_argument("--gen_tokens", type=int, default=40)
ap.add_argument("--student_gpu", type=int, default=0)
ap.add_argument("--teacher_gpu", type=int, default=1)
ap.add_argument("--out", default="outputs")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--tiny", action="store_true")
ap.add_argument("--fused", type=str2bool, default=True, help="fused LittleBit forward (same math, ~2 matmuls per layer)")
args = ap.parse_args()

sys.path.insert(0, os.path.abspath(args.repo))
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import (Gemma4ForCausalLM, Gemma4TextRotaryEmbedding,
                                                        Gemma4TextScaledWordEmbedding)
from quantization.utils.quant_util import apply_littlebit_patch
from quantization.modules import LittleBitLinear

def fused_forward(self, x):
    """Same function as the official LittleBitLinear.forward,
         y = ((((x * v2) @ sign(V)^T) * (v1*u2)) @ sign(U)^T) * u1  (+ the same with *_R) + bias,
    but with the scale vectors folded into the small (r x in) / (out x r) sign matrices and both paths concatenated:
         y = (x @ [sign(V)*v2 ; sign(V_R)*v2_R]^T) @ [sign(U)*(v1*u2)*u1^T , ...]^T
    -> two plain fp32 matmuls per layer instead of ~8 elementwise passes over the activations (fp16 overflow guards,
    casts, scaling) per path. Gradients reach U, V (through SmoothSign) and all scales exactly as before."""
    shp = x.shape
    with torch.autocast(x.device.type, enabled=False):
        q = self.quantize
        Vs = [q(self.V.float()) * self.v2.float()]
        Us = [q(self.U.float()) * (self.v1.float() * self.u2.float()) * self.u1.float().t()]
        if self.residual:
            Vs.append(q(self.V_R.float()) * self.v2_R.float())
            Us.append(q(self.U_R.float()) * (self.v1_R.float() * self.u2_R.float()) * self.u1_R.float().t())
        Vs, Us = (torch.cat(Vs, 0), torch.cat(Us, 1)) if len(Vs) > 1 else (Vs[0], Us[0])
        y = (x.reshape(-1, shp[-1]).float() @ Vs.t()) @ Us.t()
        if self.bias is not None:
            y = y + self.bias.float()
    return y.reshape(*shp[:-1], self.out_features).to(x.dtype)


if args.fused:
    LittleBitLinear.forward = fused_forward

torch.manual_seed(args.seed)
os.makedirs(args.out, exist_ok=True)
CUDA = torch.cuda.is_available() and not args.tiny
DEV_S = torch.device(f"cuda:{args.student_gpu}") if CUDA else torch.device("cpu")
DEV_T = torch.device(f"cuda:{min(args.teacher_gpu, torch.cuda.device_count() - 1)}") if CUDA else torch.device("cpu")
if CUDA:
    os.environ["LOCAL_RANK"] = str(args.student_gpu)      # official init runs its SVDs on cuda:LOCAL_RANK
LOG = open(os.path.join(args.out, "log.txt"), "a", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def gb(dev):
    return round(torch.cuda.max_memory_allocated(dev) / 2**30, 2) if dev.type == "cuda" else 0.0


# ----------------------------------------------------------------------------------------- weights
def tiny_config():
    return Gemma4TextConfig(
        vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=5, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, global_head_dim=32, hidden_size_per_layer_input=8,
        vocab_size_per_layer_input=512, num_kv_shared_layers=2, use_double_wide_mlp=True, sliding_window=16,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "full_attention"],
        final_logit_softcapping=30.0, hidden_activation="gelu_pytorch_tanh", bos_token_id=2)


def load_source():
    """-> text config, text state dict (bf16/fp32 on CPU, keys as in Gemma4ForCausalLM), PLE table (CPU), tokenizer"""
    if args.tiny:
        cfg = tiny_config()
        ref = Gemma4ForCausalLM(cfg).eval()
        with torch.no_grad():
            for n, p in ref.named_parameters():                      # norms are 1.0 at init; make the test non-trivial
                if "norm" in n: p.normal_(1.0, 0.2)
            for l in ref.model.layers: l.layer_scalar.fill_(0.7)
        sd = {k: v.clone() for k, v in ref.state_dict().items() if "embed_tokens_per_layer" not in k and k != "lm_head.weight"}
        return cfg, sd, ref.model.embed_tokens_per_layer.weight.detach().clone(), None, ref
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    cfg = AutoConfig.from_pretrained(args.model_id).get_text_config()
    path = hf_hub_download(args.model_id, "model.safetensors")
    sd, ple = {}, None
    with safe_open(path, framework="pt") as f:
        for k in f.keys():
            if not k.startswith("model.language_model."):
                continue                                             # vision / audio towers
            n = "model." + k[len("model.language_model."):]
            if n == "model.embed_tokens_per_layer.weight":
                ple = f.get_tensor(k)
            else:
                sd[n] = f.get_tensor(k)
    tok = AutoTokenizer.from_pretrained(args.model_id)
    return cfg, sd, ple, tok, None


def build(cfg, sd, dtype, device):
    """Gemma4ForCausalLM without the PLE table (vocab 1 placeholder), weights from sd, on `device`."""
    c = copy.deepcopy(cfg)
    c.vocab_size_per_layer_input = 1
    with torch.device("meta"):
        m = Gemma4ForCausalLM(c)
    sd2 = {k: v.to(dtype) for k, v in sd.items()}
    missing, unexpected = m.load_state_dict(sd2, strict=False, assign=True)
    missing = [k for k in missing if k not in ("lm_head.weight", "model.embed_tokens_per_layer.weight")]
    unexpected = [k for k in unexpected if not any(s in k for s in (".k_proj.", ".v_proj.", ".k_norm.", ".v_norm."))]
    assert not missing and not unexpected, f"missing {missing[:5]} unexpected {unexpected[:5]}"
    m.lm_head.weight = m.model.embed_tokens.weight                   # tied
    m.model.embed_tokens_per_layer.weight = nn.Parameter(torch.zeros(1, cfg.num_hidden_layers *
                                                         cfg.hidden_size_per_layer_input, dtype=dtype), requires_grad=False)
    m.model.rotary_emb = Gemma4TextRotaryEmbedding(c)                # non-persistent buffers are not in the checkpoint
    for mod in m.modules():
        if isinstance(mod, Gemma4TextScaledWordEmbedding):
            mod.embed_scale = torch.tensor(mod.scalar_embed_scale)
    bad = [n for n, t in list(m.named_parameters()) + list(m.named_buffers()) if t.is_meta]
    assert not bad, f"still on meta: {bad[:5]}"
    m.config.use_cache = False
    return m.to(device)


class PLE:
    """Per-layer embedding lookup on the CPU: table[ids] * sqrt(256) -> (B, T, layers, 256)"""
    def __init__(self, table, cfg):
        self.t, self.L, self.d = table, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input
        self.scale = float(self.d) ** 0.5

    def __call__(self, ids):
        return (self.t[ids.cpu()].float() * self.scale).view(*ids.shape, self.L, self.d)


def body(model, ids, ple_x, hidden=False, emb_dtype=None):
    dev = model.model.embed_tokens.weight.device
    ids = ids.to(dev)
    emb = model.model.embed_tokens(ids)
    dt = emb_dtype or emb.dtype
    return model.model(inputs_embeds=emb.to(dt), per_layer_inputs=ple_x.to(dev, dt), output_hidden_states=hidden,
                       use_cache=False)


def head(h, E, cap):
    z = (h.to(E.dtype) @ E.t()).float()
    return torch.tanh(z / cap) * cap if cap else z


# ----------------------------------------------------------------------------------------- data
def token_stream(split):
    if args.tiny:
        g = torch.Generator().manual_seed(1 if split == "train" else 2)
        # learnable toy language: a repeating pattern with noise
        base = torch.arange(200 * 64) % 97 + 3
        noise = torch.randint(3, 512, base.shape, generator=g)
        return torch.where(torch.rand(base.shape, generator=g) < 0.1, noise, base)
    from datasets import load_dataset
    if split == "test" or args.dataset == "wikitext2":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
        text = "\n\n".join(ds["text"])
    else:
        w = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        c4 = load_dataset("allenai/c4", data_files={"train": "en/c4-train.00000-of-01024.json.gz"}, split="train")
        text = "\n\n".join(w["text"]) + "\n\n" + "\n\n".join(c4["text"][:60000])
    ids = TOK(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    return ids


def blocks(ids, L, bos):
    n = ids.numel() // (L - 1)
    b = ids[: n * (L - 1)].view(n, L - 1)
    return torch.cat([torch.full((n, 1), bos, dtype=b.dtype), b], 1)


# ----------------------------------------------------------------------------------------- eval
@torch.no_grad()
def ppl(model, windows, ple, autocast=False):
    model.eval()
    E, cap = model.lm_head.weight, model.config.final_logit_softcapping
    nll, n = 0.0, 0
    for w in windows:
        w = w[None]
        with torch.autocast("cuda", torch.float16, enabled=autocast and CUDA):
            h = body(model, w, ple(w), emb_dtype=torch.float32 if autocast else None).last_hidden_state[0]
        tgt = w[0, 1:].to(h.device)
        for i in range(0, h.shape[0] - 1, args.kd_chunk):
            z = head(h[i:min(i + args.kd_chunk, h.shape[0] - 1)], E, cap)
            nll += F.cross_entropy(z, tgt[i:i + z.shape[0]], reduction="sum").item(); n += z.shape[0]
    return math.exp(nll / n) if nll == nll else float("nan")


@torch.no_grad()
def sample(model, ple, prompt_ids, n, autocast=False):
    model.eval()
    ids = prompt_ids.clone()
    E, cap = model.lm_head.weight, model.config.final_logit_softcapping
    for _ in range(n):
        with torch.autocast("cuda", torch.float16, enabled=autocast and CUDA):
            h = body(model, ids[None], ple(ids[None]), emb_dtype=torch.float32 if autocast else None).last_hidden_state[0, -1:]
        nxt = head(h, E, cap).argmax(-1).cpu()
        ids = torch.cat([ids, nxt])
        if nxt.item() in EOS_IDS:
            break
    out = ids[prompt_ids.numel():]
    return TOK.decode(out) if TOK is not None else str(out.tolist())


# ----------------------------------------------------------------------------------------- student
def make_student(bits):
    t0 = time.time()
    m = build(CFG, SD, torch.float32, torch.device("cpu"))
    m.model.embed_tokens.half()                                     # frozen; tied head uses it too
    for n, p in m.named_parameters():                               # official prepare_model_for_training
        if "lm_head" in n or "embed" in n:
            p.requires_grad = False
    qa = argparse.Namespace(quant_func=args.quant_func, quant_mod="LittleBitLinear", residual=args.residual,
                            split_dim=1024, eff_bit=bits, min_split_dim=8, use_itq=args.itq,
                            itq_n_iter=args.itq_iter, kv_factor=args.kv_factor, model_id=args.model_id)
    m = apply_littlebit_patch(m, qa, do_train=True).to(DEV_S)
    lbs = [x for x in m.modules() if isinstance(x, LittleBitLinear)]
    nbit = sum(x.total_bit_usage for x in lbs); npar = sum(x.in_features * x.out_features for x in lbs)
    ntrain = sum(p.numel() for p in m.parameters() if p.requires_grad)
    log(f"[{bits} BPW] LittleBit layers {len(lbs)} | weights {npar / 1e9:.3f}B -> {nbit / 8 / 2**20:.1f} MB "
        f"({nbit / npar:.4f} bits/weight) | trainable {ntrain / 1e6:.0f}M | init {time.time() - t0:.0f}s")
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.config.use_cache = False
    return m, dict(lb_layers=len(lbs), weights=npar, bits_per_weight=nbit / npar, lb_mb=nbit / 8 / 2**20)


class HeadKD(torch.autograd.Function):
    """sum over tokens of KL(teacher || student) through the soft-capped tied head: same value and gradient as the
    official F.kl_div(log_softmax(s), softmax(t)) (before /B), computed CHUNK tokens at a time. The gradient w.r.t.
    the student's final hidden state, ((p_s - p_t) * softcap') @ E, is formed in the forward pass, so nothing is
    recomputed and the (tokens x 262k) logits never exist in full."""
    @staticmethod
    def forward(ctx, hs, ht, E, cap, chunk):
        tot = torch.zeros((), device=hs.device, dtype=torch.float32)
        g = torch.empty_like(hs)
        for i in range(0, hs.shape[0], chunk):
            zs = (hs[i:i + chunk].to(E.dtype) @ E.t()).float()
            zt = (ht[i:i + chunk].to(E.dtype) @ E.t()).float()
            ts = torch.tanh(zs / cap) if cap else None
            ls = F.log_softmax(ts * cap if cap else zs, -1); del zs
            lt = F.log_softmax(torch.tanh(zt / cap) * cap if cap else zt, -1); del zt
            pt = lt.exp()
            tot += (pt * (lt - ls)).sum()
            dz = ls.exp().sub_(pt)
            if cap:
                dz.mul_(1 - ts * ts)
            g[i:i + chunk] = (dz.to(E.dtype) @ E).to(g.dtype)
            del ls, lt, pt, dz, ts
        ctx.save_for_backward(g)
        return tot

    @staticmethod
    def backward(ctx, go):
        g, = ctx.saved_tensors
        return g * go.to(g.dtype), None, None, None, None


PROF = {}


def sync():
    torch.cuda.synchronize(DEV_S); torch.cuda.synchronize(DEV_T)


@torch.no_grad()
def diagnose(student, teacher, tag):
    """where does the student go wrong? weight error per matrix type, hidden-state error per layer"""
    student.eval()
    err = {}
    for name, mod in student.named_modules():
        if not isinstance(mod, LittleBitLinear):
            continue
        W = SD[name + ".weight"].to(DEV_S, torch.float32)

        def rec(sfx=""):
            U, V = torch.sign(getattr(mod, "U" + sfx).float()), torch.sign(getattr(mod, "V" + sfx).float())
            return ((U * (getattr(mod, "u1" + sfx).float().t() @ getattr(mod, "u2" + sfx).float())) @
                    (V * (getattr(mod, "v1" + sfx).float().t() @ getattr(mod, "v2" + sfx).float())))
        Wh = rec() + (rec("_R") if mod.residual else 0)
        err.setdefault(name.split(".")[-1], []).append(((W - Wh).norm() / W.norm()).item())
        del W, Wh
    log(f"[{tag}] weight rel. error by type (mean/max): " +
        ", ".join(f"{k} {sum(v) / len(v):.2f}/{max(v):.2f}" for k, v in err.items()))
    x = EVAL[:1, : args.seqlen]; px = PLE_(x)
    ht = [h.float().to(DEV_S) for h in body(teacher, x, px, hidden=True).hidden_states]
    with torch.autocast("cuda", torch.float16, enabled=CUDA):
        hs = [h.float() for h in body(student, x, px, hidden=True, emb_dtype=torch.float32).hidden_states]
    rel = [((a - b).norm() / b.norm()).item() for a, b in zip(hs, ht)]
    rms_t = [b.pow(2).mean().sqrt().item() for b in ht]; rms_s = [a.pow(2).mean().sqrt().item() for a in hs]
    pick = sorted({0, 1, 2, 5, 10, 14, 15, 20, 25, 30, len(rel) - 1} & set(range(len(rel))))
    log(f"[{tag}] hidden-state rel. error by layer: " + " ".join(f"L{i}:{rel[i]:.2f}" for i in pick))
    log(f"[{tag}] hidden RMS teacher/student: " + " ".join(f"L{i}:{rms_t[i]:.0f}/{rms_s[i]:.0f}" for i in pick))
    student.train()
    return dict(weight_err={k: sum(v) / len(v) for k, v in err.items()}, hidden_err=rel)


def train(student, teacher, data, steps, tag, batch):
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    wu = max(1, int(args.warmup * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / wu if s < wu else 0.5 * (1 + math.cos(math.pi * (s - wu) / max(1, steps - wu))))
    # the loss starts around 1e4 (summed over tokens); the default scale 65536 overflowed fp16 for ~17 steps
    scaler = torch.amp.GradScaler("cuda", init_scale=1.0, enabled=CUDA)
    E, cap = student.lm_head.weight, student.config.final_logit_softcapping
    teacher.eval(); student.train()
    order = torch.randperm(data.shape[0], generator=torch.Generator().manual_seed(args.seed))
    k, t0, hist, tok = 0, time.time(), [], 0
    for step in range(steps):
        tot = dict(kd=0.0, l2l=0.0)
        for _ in range(args.accum):
            idx = order[torch.arange(k, k + batch) % data.shape[0]]; k += batch
            x = data[idx]; px = PLE_(x)
            prof = CUDA and 2 <= step < 7
            if prof: sync(); tp = [time.time()]
            with torch.no_grad():
                to = body(teacher, x, px, hidden=True)
                ht = [h.to(DEV_S) for h in to.hidden_states[1:]]
                hT = to.last_hidden_state.to(DEV_S)
                del to
            if prof: sync(); tp.append(time.time())
            with torch.autocast("cuda", torch.float16, enabled=CUDA):
                so = body(student, x, px, hidden=True, emb_dtype=torch.float32)
            hs, hS = so.hidden_states[1:], so.last_hidden_state
            l2l = sum(F.mse_loss(a.float(), b.float()) for a, b in zip(hs, ht)) * args.l2l
            hS2, hT2 = hS.reshape(-1, hS.shape[-1]), hT.reshape(-1, hT.shape[-1])
            kd = HeadKD.apply(hS2, hT2, E, cap, args.kd_chunk) / x.shape[0]
            loss = (kd + l2l) / args.accum
            if prof: sync(); tp.append(time.time())
            scaler.scale(loss).backward()
            if prof:
                sync(); tp.append(time.time())
                for j, nm in enumerate(("teacher fwd", "student fwd + losses", "backward")):
                    PROF[nm] = PROF.get(nm, 0.0) + tp[j + 1] - tp[j]
            tot["kd"] += kd.detach().item() / args.accum; tot["l2l"] += l2l.detach().item() / args.accum
            tok += x.numel()
            del so, hs, hS, ht, hT, loss
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
        hist.append(dict(step=step + 1, **tot, grad_norm=gn))
        if (step + 1) % max(1, steps // 10) == 0 or step == 0:
            el = time.time() - t0
            log(f"[{tag}] step {step + 1}/{steps} kd {tot['kd']:.3f} l2l {tot['l2l']:.3f} gnorm {gn:.2f} "
                f"lr {sched.get_last_lr()[0]:.2e} | {tok / el:.0f} tok/s | GPU mem student {gb(DEV_S)} GB, teacher {gb(DEV_T)} GB")
        if args.eval_every and (step + 1) % args.eval_every == 0:
            log(f"[{tag}] step {step + 1} eval PPL {ppl(student, EVAL, PLE_, autocast=True):.3f}"); student.train()
    el = time.time() - t0
    if PROF:
        n = sum(PROF.values())
        log(f"[{tag}] time per micro-step (batch {batch} x {args.seqlen}): " +
            ", ".join(f"{k} {v / 5 * 1000:.0f} ms ({v / n * 100:.0f}%)" for k, v in PROF.items()))
        PROF.clear()
    return dict(batch=batch, steps=steps, tokens=tok, seconds=round(el), tok_per_s=round(tok / el), first=hist[0], last=hist[-1],
                peak_student_gb=gb(DEV_S), peak_teacher_gb=gb(DEV_T))


def save_student(student, bits, info):
    from safetensors.torch import save_file
    d = os.path.join(args.out, f"gemma4_e2b_lb{bits}")
    os.makedirs(d, exist_ok=True)
    st = {k: v.detach().cpu().contiguous() for k, v in student.state_dict().items()
          if "embed_tokens" not in k and not k.startswith("lm_head")}
    st = {k: (v.to(torch.bfloat16) if v.dtype == torch.float32 and "packed" not in k else v) for k, v in st.items()}
    save_file(st, os.path.join(d, "model.safetensors"))
    json.dump(dict(model_id=args.model_id, eff_bit=bits, quant_func=args.quant_func, residual=args.residual,
                   use_itq=args.itq, itq_n_iter=args.itq_iter, kv_factor=args.kv_factor, split_dim=1024, min_split_dim=8,
                   note="text decoder only; embed_tokens, lm_head (tied) and the PLE table are unchanged from model_id",
                   **info), open(os.path.join(d, "littlebit_config.json"), "w"), indent=2)
    CFG.to_json_file(os.path.join(d, "config.json"))
    mb = os.path.getsize(os.path.join(d, "model.safetensors")) / 2**20
    log(f"[{bits} BPW] saved {d} ({mb:.1f} MB)")
    return mb


# ----------------------------------------------------------------------------------------- main
t_start = time.time()
if CUDA:
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i); log(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.1f} GB")
CFG, SD, PLE_T, TOK, REF = load_source()
PLE_ = PLE(PLE_T, CFG)
nbody = sum(v.numel() for k, v in SD.items() if "embed" not in k)
log(f"source loaded in {time.time() - t_start:.0f}s | decoder {nbody / 1e9:.3f}B | embed {SD['model.embed_tokens.weight'].numel() / 1e9:.3f}B"
    f" | PLE table {PLE_T.numel() / 1e9:.3f}B (CPU)")
BOS = CFG.bos_token_id if TOK is None else TOK.bos_token_id
EVAL = blocks(token_stream("test"), args.eval_seqlen, BOS)[: args.eval_windows]
TRAIN = blocks(token_stream("train"), args.seqlen, BOS)
if args.max_train_tokens:
    TRAIN = TRAIN[: max(1, args.max_train_tokens // args.seqlen)]
log(f"data: train {TRAIN.shape[0]} x {args.seqlen} = {TRAIN.numel():,} tokens | eval {EVAL.shape[0]} x {args.eval_seqlen}")
if TOK is not None:
    _t = TOK.apply_chat_template([{"role": "user", "content": "Explain what a CPU does, in two sentences."}],
                                 add_generation_prompt=True, tokenize=False)
    PROMPT = TOK(_t, add_special_tokens=False, return_tensors="pt").input_ids[0]
    if PROMPT[0].item() != TOK.bos_token_id:
        PROMPT = torch.cat([torch.tensor([TOK.bos_token_id]), PROMPT])
else:
    PROMPT = EVAL[0, :20]
EOS_IDS = set()
if TOK is not None:
    from transformers import GenerationConfig
    try:
        e = GenerationConfig.from_pretrained(args.model_id).eos_token_id
        EOS_IDS |= set(e if isinstance(e, list) else [e])
    except Exception:
        pass
    EOS_IDS.add(TOK.eos_token_id)
R = dict(args=vars(args))

if args.tiny:      # loader check: our build + external PLE == the stock HF model
    m = build(CFG, SD, torch.float32, torch.device("cpu")).eval()
    w = EVAL[:1, :64]
    with torch.no_grad():
        a = REF(input_ids=w).logits
        h = body(m, w, PLE_(w)).last_hidden_state
        b = head(h, m.lm_head.weight, CFG.final_logit_softcapping)
    d = (a - b).abs().max().item()
    log(f"tiny loader check: max |logit diff| vs stock model = {d:.2e}", "OK" if d < 1e-4 else "MISMATCH")
    assert d < 1e-4
    del m

# ---- teacher: fp16 if it matches fp32, else fp32
tdt = {"fp16": torch.float16, "fp32": torch.float32}
teacher = None
if args.mode == "smoke" or args.teacher_dtype == "auto":
    res = {}
    for name in ("fp32", "fp16") if CUDA else ("fp32",):
        t = build(CFG, SD, tdt[name], DEV_T)
        t0 = time.time(); res[name] = ppl(t, EVAL, PLE_); el = time.time() - t0
        log(f"teacher {name}: PPL {res[name]:.3f} on {EVAL.numel():,} tokens ({el:.0f}s) | GPU mem {gb(DEV_T)} GB")
        if name == "fp32": log(f"teacher fp32 sample: {sample(t, PLE_, PROMPT, args.gen_tokens)!r}")
        del t; gc.collect(); torch.cuda.empty_cache() if CUDA else None
    ok16 = "fp16" in res and res["fp16"] == res["fp16"] and abs(res["fp16"] / res["fp32"] - 1) < 0.01
    choice = "fp16" if (args.teacher_dtype == "auto" and ok16) or args.teacher_dtype == "fp16" else "fp32"
    log(f"teacher dtype -> {choice}" + ("" if ok16 or not CUDA else " (fp16 differs from fp32 by >1% or overflowed)"))
    R["teacher_ppl"] = res; R["teacher_dtype"] = choice
else:
    choice = args.teacher_dtype
if CUDA: torch.cuda.reset_peak_memory_stats(DEV_T)
teacher = build(CFG, SD, tdt[choice], DEV_T).eval()
for p in teacher.parameters():
    p.requires_grad = False

R["runs"] = {}
BITS = [float(b) for b in args.bits.split(",")]
BATCH = [int(b) for b in args.batch.split(",")]
BATCH = BATCH * len(BITS) if len(BATCH) == 1 else BATCH
def run_one(bits, batch):
    student = None
    try:
        student, info = make_student(bits)
        p0 = ppl(student, EVAL, PLE_, autocast=True)
        log(f"[{bits} BPW] PPL right after LittleBit-2 init (no training): {p0:.2f}")
        d0 = diagnose(student, teacher, f"{bits} BPW init")
        tr = train(student, teacher, TRAIN, args.steps, f"{bits} BPW", batch)
        d1 = diagnose(student, teacher, f"{bits} BPW trained")
        p1 = ppl(student, EVAL, PLE_, autocast=True)
        s = sample(student, PLE_, PROMPT, args.gen_tokens, autocast=True)
        log(f"[{bits} BPW] PPL after {tr['steps']} steps / {tr['tokens']:,} tokens: {p1:.2f} | sample: {s!r}")
        mb = save_student(student, bits, info)
        R["runs"][str(bits)] = dict(**info, ppl_init=p0, ppl_trained=p1, sample=s, saved_mb=mb, diag_init=d0, diag_trained=d1, **tr)
        return True
    except torch.OutOfMemoryError as e:
        log(f"[{bits} BPW] OUT OF GPU MEMORY at batch {batch} (student peak {gb(DEV_S)} GB): {str(e).splitlines()[0][:80]}")
        R["runs"][str(bits)] = dict(error=f"OOM at batch {batch}", peak_student_gb=gb(DEV_S))
        return False
    finally:
        del student; gc.collect(); torch.cuda.empty_cache() if CUDA else None


for bits, batch in zip(BITS, BATCH):
    while True:                      # out of memory -> halve the batch and start this bit width again
        if CUDA: torch.cuda.reset_peak_memory_stats(DEV_S)
        if run_one(bits, batch) or batch == 1:
            break
        batch //= 2
        log(f"[{bits} BPW] retrying with batch {batch}")

R["total_seconds"] = round(time.time() - t_start)
json.dump(R, open(os.path.join(args.out, "results.json"), "w"), indent=2)
log("\n================ SUMMARY ================")
if "teacher_ppl" in R:
    log("teacher PPL: " + ", ".join(f"{k} {v:.3f}" for k, v in R["teacher_ppl"].items()) + f" -> using {R.get('teacher_dtype')}")
for b, r in R["runs"].items():
    if "error" in r:
        log(f"{b} BPW: {r['error']} (student peak {r['peak_student_gb']} GB) - retry with a smaller --seqlen"); continue
    log(f"{b} BPW (batch {r['batch']}): {r['bits_per_weight']:.3f} real bits/weight, {r['lb_mb']:.0f} MB | PPL init {r['ppl_init']:.1f} -> "
        f"{r['ppl_trained']:.2f} after {r['tokens']:,} tokens | loss kd {r['first']['kd']:.2f}->{r['last']['kd']:.2f}, "
        f"l2l {r['first']['l2l']:.2f}->{r['last']['l2l']:.2f} | {r['tok_per_s']} tok/s | peak GPU student {r['peak_student_gb']} GB,"
        f" teacher {r['peak_teacher_gb']} GB")
    if r["tok_per_s"]:
        log(f"    -> 11 h on Kaggle at this speed = {r['tok_per_s'] * 11 * 3600 / 1e6:.0f}M training tokens")
log(f"total time {R['total_seconds']}s")
