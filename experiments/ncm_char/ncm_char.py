"""
Tiny character-level Next-Concept Model (NCM-style coarse-to-fine generation) vs a normal char-by-char model.

  1. tok  : multiscale residual VQ tokenizer. A 128-char window -> encoder -> latent (128 x DL). Residual quantization
            over scales 1, 2, 4, ..., 128: at scale s the residual is average-pooled to s positions, each snapped to the
            nearest code of a shared codebook, repeated back to 128 and subtracted. Decoder: sum of all levels -> chars.
  2. gen  : transformer that predicts the codes level by level. All positions of a level are predicted in parallel
            from the coarser levels (block-causal mask), so a 128-char window takes 8 forward passes.
  3. ar   : baseline, same transformer size, predicts one char at a time (128 passes).
  4. eval : bits per char, speed, samples, and what each level "means" (decode with only the first k levels).

usage: python ncm_char.py tok|gen|ar|eval [--steps N]
"""
import argparse, json, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(6)
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data", "tinystories", "TinyStoriesV2-GPT4-valid.txt")
N, SCALES, DL, K = 128, [1, 2, 4, 8, 16, 32, 64, 128], 64, 512
SEQ = sum(SCALES)                                              # 255 code positions per window
ap = argparse.ArgumentParser()
ap.add_argument("mode"); ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-3)
args = ap.parse_args()

# ------------------------------------------------------------------------------------------------ data
def load():
    cache = os.path.join(HERE, "chars.npz")
    if os.path.exists(cache):
        z = np.load(cache); return z["ids"], z["vocab"]
    t = open(DATA, encoding="utf-8").read().replace("<|endoftext|>\n", "\n").replace("<|endoftext|>", "\n")
    b = np.frombuffer(t.encode("ascii", "replace"), np.uint8)
    vocab = np.unique(b); lut = np.zeros(256, np.int64); lut[vocab] = np.arange(len(vocab))
    ids = lut[b].astype(np.uint8); np.savez(cache, ids=ids, vocab=vocab); return ids, vocab

IDS, VOCAB = load(); V = len(VOCAB)
split = int(len(IDS) * 0.95); TRAIN, VAL = torch.from_numpy(IDS[:split].astype(np.int64)), torch.from_numpy(IDS[split:].astype(np.int64))
def batch(src, B, g=None):
    o = torch.randint(0, len(src) - N, (B,), generator=g)
    return torch.stack([src[i:i + N] for i in o.tolist()])
def text(ids): return bytes(VOCAB[np.asarray(ids)].tolist()).decode("ascii", "replace")

def encoder(D, L, H=4):
    return nn.TransformerEncoder(nn.TransformerEncoderLayer(D, H, 4 * D, 0.0, "gelu", batch_first=True, norm_first=True), L,
                                 enable_nested_tensor=False)

# ------------------------------------------------------------------------------------------------ 1. tokenizer
class Tok(nn.Module):
    def __init__(s, D=128, L=2):
        super().__init__()
        s.emb, s.pos, s.enc, s.to_l = nn.Embedding(V, D), nn.Parameter(torch.randn(N, D) * .02), encoder(D, L), nn.Linear(D, DL)
        s.cb = nn.Parameter(torch.randn(K, DL) * .1)
        s.from_l, s.dpos, s.dec, s.out = nn.Linear(DL, D), nn.Parameter(torch.randn(N, D) * .02), encoder(D, L), nn.Linear(D, V)

    def encode(s, x): return F.layer_norm(s.to_l(s.enc(s.emb(x) + s.pos)), (DL,))   # unit-scale latent: VQ stays stable
    def lookup(s, rp):
        d = rp.pow(2).sum(-1, keepdim=True) - 2 * rp @ s.cb.T + s.cb.pow(2).sum(-1)
        return d.argmin(-1)
    def quantize(s, f):
        r, fhat, codes, loss, pooled = f, torch.zeros_like(f), [], 0.0, []
        for sc in SCALES:
            rp = r.reshape(r.shape[0], sc, N // sc, DL).mean(2)
            idx = s.lookup(rp); q = s.cb[idx]
            loss = loss + F.mse_loss(q, rp.detach()) + 0.25 * F.mse_loss(rp, q.detach())
            up = (rp + (q - rp).detach()).repeat_interleave(N // sc, 1)
            fhat, r = fhat + up, r - up
            codes.append(idx); pooled.append(rp.detach().reshape(-1, DL))
        return fhat, codes, loss / len(SCALES), pooled
    def decode(s, fhat): return s.out(s.dec(s.from_l(fhat) + s.dpos))
    def fhat_from_codes(s, codes):                              # sum of the given levels, at full resolution
        f = 0
        for sc, idx in zip(SCALES, codes): f = f + s.cb[idx].repeat_interleave(N // sc, 1)
        return f

# ------------------------------------------------------------------------------------------------ 2./3. generators
LEVEL = torch.cat([torch.full((sc,), k) for k, sc in enumerate(SCALES)])
START = torch.cat([torch.arange(sc) * (N // sc) for sc in SCALES])
BLOCK_MASK = torch.where(LEVEL[None, :] <= LEVEL[:, None], 0.0, float("-inf"))     # see own and coarser levels
CAUSAL = torch.triu(torch.full((N, N), float("-inf")), 1)

class Gen(nn.Module):
    def __init__(s, D=192, L=4):
        super().__init__()
        s.inp, s.start, s.lvl, s.pos = nn.Linear(DL, D), nn.Parameter(torch.randn(D) * .02), nn.Embedding(len(SCALES), D), nn.Embedding(N, D)
        s.enc, s.norm, s.head = encoder(D, L), nn.LayerNorm(D), nn.Linear(D, K)
    def inputs(s, tok, codes, B=None):
        """level 0 input = start token; level k input = cumulative latent of levels < k, pooled to scale k"""
        B = codes[0].shape[0] if codes else B; xs = [s.start.expand(B, 1, -1)]; cum = 0
        for k in range(1, len(codes) + 1):
            if k >= len(SCALES): break
            cum = cum + tok.cb[codes[k - 1]].repeat_interleave(N // SCALES[k - 1], 1)
            xs.append(s.inp(cum.reshape(B, SCALES[k], N // SCALES[k], DL).mean(2)))
        return torch.cat(xs, 1)
    def forward(s, x):
        T = x.shape[1]
        h = x + s.lvl(LEVEL[:T]) + s.pos(START[:T])
        return s.head(s.norm(s.enc(h, mask=BLOCK_MASK[:T, :T])))

class AR(nn.Module):
    def __init__(s, D=192, L=4):
        super().__init__()
        s.emb, s.pos, s.enc, s.norm, s.head = nn.Embedding(V + 1, D), nn.Embedding(N, D), encoder(D, L), nn.LayerNorm(D), nn.Linear(D, V)
    def forward(s, x):                                          # x: B x T, token V = start
        T = x.shape[1]
        return s.head(s.norm(s.enc(s.emb(x) + s.pos(torch.arange(T)), mask=CAUSAL[:T, :T], is_causal=True)))

def nparams(m): return sum(p.numel() for p in m.parameters())
def path(n): return os.path.join(HERE, n + ".pt")

def train(model, loss_fn, name, steps, extra=None):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    wu = 200
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / wu) * 0.5 * (1 + math.cos(math.pi * min(1, s / steps))))
    print(f"[{name}] {nparams(model) / 1e6:.2f}M params, {steps} steps, batch {args.batch}", flush=True)
    t0 = time.time()
    for step in range(1, steps + 1):
        loss, info = loss_fn(batch(TRAIN, args.batch))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if extra: extra(step)
        if step % 100 == 0 or step in (1, 10, 30):
            print(f"[{name}] step {step}/{steps} {info} | {(time.time() - t0) / step:.3f}s/step", flush=True)
    torch.save(model.state_dict(), path(name))

def load_tok():
    t = Tok(); t.load_state_dict(torch.load(path("tok"))); t.eval(); [p.requires_grad_(False) for p in t.parameters()]; return t

# ------------------------------------------------------------------------------------------------ modes
if args.mode == "tok":
    tok = Tok(); usage = torch.zeros(K); pool_keep = []
    def lf(x):
        fhat, codes, vq, pooled = tok.quantize(tok.encode(x))
        rec = F.cross_entropy(tok.decode(fhat).reshape(-1, V), x.reshape(-1))
        for c in codes: usage.add_(torch.bincount(c.reshape(-1), minlength=K).float())
        pool_keep[:] = [torch.cat(pooled)]
        return rec + vq, f"recon {rec.item():.3f} vq {vq.item():.4f} codes used {(usage > 0).sum().item()}/{K}"
    def restart(step):                                          # re-seed dead codes from current residuals
        if step % 100 == 0:
            dead = (usage == 0).nonzero().squeeze(1)
            if len(dead) and pool_keep:
                src = pool_keep[0]; pick = src[torch.randint(0, len(src), (len(dead),))]
                with torch.no_grad(): tok.cb[dead] = pick + 0.01 * torch.randn_like(pick)
            usage.zero_()
    train(tok, lf, "tok", args.steps, restart)

elif args.mode == "gen":
    tok = load_tok(); gen = Gen()
    def lf(x):
        with torch.no_grad(): _, codes, _, _ = tok.quantize(tok.encode(x))
        logits = gen(gen.inputs(tok, codes))
        loss = F.cross_entropy(logits.reshape(-1, K), torch.cat(codes, 1).reshape(-1))
        return loss, f"code loss {loss.item():.3f} = {loss.item() * SEQ / N / math.log(2):.3f} bits/char"
    train(gen, lf, "gen", args.steps)

elif args.mode == "ar":
    ar = AR()
    def lf(x):
        inp = torch.cat([torch.full((x.shape[0], 1), V), x[:, :-1]], 1)
        loss = F.cross_entropy(ar(inp).reshape(-1, V), x.reshape(-1))
        return loss, f"loss {loss.item():.3f} = {loss.item() / math.log(2):.3f} bits/char"
    train(ar, lf, "ar", args.steps)

elif args.mode == "eval":
    tok = load_tok(); gen = Gen(); gen.load_state_dict(torch.load(path("gen"))); gen.eval()
    ar = AR(); ar.load_state_dict(torch.load(path("ar"))); ar.eval()
    g = torch.Generator().manual_seed(0); R = {}
    with torch.no_grad():
        acc, gl, al = [], [], []
        for _ in range(40):
            x = batch(VAL, 64, g)
            fhat, codes, _, _ = tok.quantize(tok.encode(x))
            acc.append((tok.decode(fhat).argmax(-1) == x).float().mean().item())
            gl.append(F.cross_entropy(gen(gen.inputs(tok, codes)).reshape(-1, K), torch.cat(codes, 1).reshape(-1)).item())
            inp = torch.cat([torch.full((64, 1), V), x[:, :-1]], 1)
            al.append(F.cross_entropy(ar(inp).reshape(-1, V), x.reshape(-1)).item())
        R["tokenizer_char_accuracy"] = float(np.mean(acc))
        R["ncm_bits_per_char"] = float(np.mean(gl)) * SEQ / N / math.log(2)
        R["ar_bits_per_char"] = float(np.mean(al)) / math.log(2)
        R["params"] = dict(tok=nparams(tok), gen=nparams(gen), ar=nparams(ar))

        # what does each level hold? decode a real window from only its first k levels
        x = batch(VAL, 1, torch.Generator().manual_seed(7)); _, codes, _, _ = tok.quantize(tok.encode(x))
        R["levels_real"] = {"original": text(x[0])}
        for k in range(1, len(SCALES) + 1):
            R["levels_real"][f"levels 1-{k} ({sum(SCALES[:k])} codes)"] = text(tok.decode(tok.fhat_from_codes(codes[:k])).argmax(-1)[0])

        def sample_logits(lg, T=0.8, topk=40):
            v, i = lg.div(T).topk(topk, -1); return i.gather(-1, torch.multinomial(v.softmax(-1).reshape(-1, topk), 1).reshape(*v.shape[:-1], 1)).squeeze(-1)

        def ncm_generate(B, keep=None):
            codes = []
            for k in range(len(SCALES)):
                lg = gen(gen.inputs(tok, codes, B))[:, -SCALES[k]:]      # one pass per level, all its positions at once
                codes.append(sample_logits(lg))
            return codes
        def ar_generate(B):
            x = torch.full((B, 1), V)
            for t in range(N): x = torch.cat([x, sample_logits(ar(x)[:, -1:])], 1)
            return x[:, 1:]

        torch.manual_seed(1); B = 8
        t = time.time(); codes = ncm_generate(B); out = tok.decode(tok.fhat_from_codes(codes)).argmax(-1); tn = time.time() - t
        R["ncm_samples"] = [text(o) for o in out]
        R["ncm_sample_levels"] = {f"levels 1-{k}": text(tok.decode(tok.fhat_from_codes(codes[:k])).argmax(-1)[0]) for k in range(1, len(SCALES) + 1)}
        t = time.time(); out = ar_generate(B); ta = time.time() - t
        R["ar_samples"] = [text(o) for o in out]
        R["time_8x128_chars"] = dict(ncm_s=tn, ncm_passes=len(SCALES), ar_s=ta, ar_passes=N, note="no KV cache in either")
    json.dump(R, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in R.items() if "samples" not in k and "levels" not in k}, indent=1))
    print("\n--- one real window decoded from the first k levels:")
    for k, v in R["levels_real"].items(): print(f"{k:>26}: {v!r}")
    print("\n--- NCM samples:"); [print(" ", repr(s)) for s in R["ncm_samples"][:4]]
    print("\n--- one NCM sample, level by level:"); [print(f"{k:>12}: {v!r}") for k, v in R["ncm_sample_levels"].items()]
    print("\n--- char-by-char samples:"); [print(" ", repr(s)) for s in R["ar_samples"][:4]]
