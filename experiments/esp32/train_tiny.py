"""
train_tiny.py - a tiny byte-level OPT-style model for the ESP32-C6, trained on TinyStories, then
converted to LittleBit (Dual-SVID + residual + SmoothSign) and fine-tuned with distillation (QAT).

Architecture = OPT (pre-LN, learned positions, ReLU, biases, tied head) so the existing Purana tools
(.prna, purana_ref.py, purana.exe) can run and check it. Vocabulary = the 256 byte values.

  python tiny/train_tiny.py --phase fp  --steps 3000             -> tiny/fp.pt
  python tiny/train_tiny.py --phase qat --steps 2000 --bpw 2.0   -> tiny/lb_2.0.pt
"""
import argparse, copy, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools")); sys.path.insert(0, HERE)   # repo layout or flat (Kaggle)
import lb_core as lb

SEP = 2   # byte 0x02 marks the boundary between stories


def load_text(path, max_chars=None):
    txt = open(path, encoding="utf-8").read(max_chars) if max_chars else open(path, encoding="utf-8").read()
    for a, b in [("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("—", "-"), ("–", "-"),
                 ("…", "...")]:
        txt = txt.replace(a, b)
    return np.frombuffer(txt.replace("<|endoftext|>", chr(SEP)).encode("utf-8"), np.uint8)


def load_data(path, val_path=None, max_chars=None):
    """train/val bytes. With val_path: train on all of `path`, validate on `val_path` (e.g. TinyStories valid)."""
    if val_path:
        return load_text(path, max_chars), load_text(val_path)
    txt = open(path, encoding="utf-8").read()
    for a, b in [("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("—", "-"), ("–", "-"),
                 ("…", "...")]:
        txt = txt.replace(a, b)
    txt = txt.replace("<|endoftext|>", chr(SEP))
    data = np.frombuffer(txt.encode("utf-8"), np.uint8)
    n = int(len(data) * 0.95)
    return data[:n], data[n:]


class Block(nn.Module):
    def __init__(self, D, H, FF):
        super().__init__()
        self.H = H
        self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.q, self.k, self.v, self.o = (nn.Linear(D, D) for _ in range(4))
        self.fc1, self.fc2 = nn.Linear(D, FF), nn.Linear(FF, D)

    def forward(self, x):
        B, T, D = x.shape
        h = self.ln1(x)
        sh = lambda t: t.view(B, T, self.H, D // self.H).transpose(1, 2)
        a = F.scaled_dot_product_attention(sh(self.q(h)), sh(self.k(h)), sh(self.v(h)), is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        return x + self.fc2(F.relu(self.fc1(self.ln2(x))))


class TinyOPT(nn.Module):
    def __init__(self, D=192, L=4, H=6, FF=768, ctx=128):
        super().__init__()
        self.cfg = dict(D=D, L=L, H=H, FF=FF, ctx=ctx)
        self.tok, self.pos = nn.Embedding(256, D), nn.Embedding(ctx, D)
        self.blocks = nn.ModuleList(Block(D, H, FF) for _ in range(L))
        self.lnf = nn.LayerNorm(D)
        nn.init.normal_(self.tok.weight, std=0.02); nn.init.normal_(self.pos.weight, std=0.01)

    def forward(self, ids):
        x = self.tok(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        for b in self.blocks:
            x = b(x)
        return self.lnf(x) @ self.tok.weight.T


def to_littlebit(model, bpw, sign="smooth"):
    for b in model.blocks:
        for n in ("q", "k", "v", "o", "fc1", "fc2"):
            setattr(b, n, lb.LittleBitLinear(getattr(b, n), bpw, residual=True, sign=sign))
    lbs = [m for m in model.modules() if isinstance(m, lb.LittleBitLinear)]
    return sum(m.bits() for m in lbs) / sum(m.dout * m.din for m in lbs)


DEV = torch.device("cpu")


def batches(data, B, T, gen):
    while True:
        ix = gen.integers(0, len(data) - T - 1, B)
        x = torch.from_numpy(np.stack([data[i:i + T + 1] for i in ix]).astype(np.int64)).to(DEV)
        yield x[:, :-1], x[:, 1:]


@torch.no_grad()
def evaluate(model, val, T, n=40):
    model.eval()
    g = np.random.default_rng(123); tot = 0.0
    it = batches(val, 16, T, g)
    for _ in range(n):
        x, y = next(it); tot += F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    model.train()
    return tot / n / math.log(2)   # bits per byte


@torch.no_grad()
def sample(model, prompt="Once upon a time", n=200, temp=0.8, seed=0):
    model.eval()
    g = torch.Generator().manual_seed(seed)
    ids = list(prompt.encode())
    T = model.cfg["ctx"]
    for _ in range(n):
        x = torch.tensor([ids[-T:]], device=DEV)
        p = F.softmax(model(x)[0, -1] / temp, -1)
        nxt = int(torch.multinomial(p.cpu(), 1, generator=g))
        if nxt == SEP: break
        ids.append(nxt)
    model.train()
    return bytes(ids).decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["fp", "qat"], required=True)
    ap.add_argument("--data", default=os.path.join(os.path.dirname(HERE), "data", "tinystories", "TinyStoriesV2-GPT4-valid.txt"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--bpw", type=float, default=2.0)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--val", default=None, help="separate validation text (train then uses all of --data)")
    ap.add_argument("--max-chars", type=int, default=None, help="read at most this many characters of --data")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", default=HERE)
    a = ap.parse_args()
    global DEV
    DEV = torch.device(a.device)
    torch.set_num_threads(a.threads); torch.manual_seed(0)
    train, val = load_data(a.data, a.val, a.max_chars)
    print(f"data: {len(train) / 1e6:.1f}M train bytes, {len(val) / 1e6:.2f}M val bytes | device {DEV}", flush=True)

    if a.phase == "fp":
        model = TinyOPT().to(DEV); teacher = None
        lr = a.lr or 2e-3; out = os.path.join(a.out_dir, "fp.pt")
    else:
        ck = torch.load(os.path.join(a.out_dir, "fp.pt"), map_location="cpu")
        teacher = TinyOPT(**ck["cfg"]); teacher.load_state_dict(ck["state"]); teacher.to(DEV).eval()
        for p in teacher.parameters(): p.requires_grad = False
        print(f"teacher (fp32): {evaluate(teacher, val, teacher.cfg['ctx']):.4f} bits/byte", flush=True)
        model = copy.deepcopy(teacher)
        for p in model.parameters(): p.requires_grad = True
        real = to_littlebit(model, a.bpw)
        print(f"LittleBit target {a.bpw} -> real {real:.4f} bits/weight; after Dual-SVID init: "
              f"{evaluate(model, val, model.cfg['ctx']):.4f} bits/byte", flush=True)
        lr = a.lr or 1e-3; out = os.path.join(a.out_dir, f"lb_{a.bpw}.pt")
    T = model.cfg["ctx"]
    nparam = sum(p.numel() for p in model.parameters())
    print(f"model: {model.cfg} | {nparam / 1e6:.2f}M parameters | lr {lr} | {a.steps} steps x {a.batch}x{T} bytes", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0 if teacher else 0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lb.cosine_with_warmup(s, a.steps, 0.03))
    it = batches(train, a.batch, T, np.random.default_rng(0))
    t0 = time.time(); run = 0.0
    for step in range(1, a.steps + 1):
        x, y = next(it)
        logits = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        if teacher is not None:   # distillation: match the fp32 model's next-byte distribution (per byte)
            with torch.no_grad():
                tl = teacher(x)
            loss = loss + F.kl_div(F.log_softmax(logits, -1).flatten(0, 1), F.log_softmax(tl, -1).flatten(0, 1),
                                   log_target=True, reduction="batchmean")
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 100 == 0 or step == a.steps:
            el = time.time() - t0
            msg = f"step {step:5d}/{a.steps} | loss {run:.4f} | {el / step:.2f}s/step | ETA {el / step * (a.steps - step) / 60:.1f} min"
            if step % 500 == 0 or step == a.steps:
                msg += f" | val {evaluate(model, val, T):.4f} bits/byte"
            print(msg, flush=True)
    torch.save({"cfg": model.cfg, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "bpw": a.bpw if teacher else None,
                "phase": a.phase}, out)
    print(f"saved {out}\nsample:\n{sample(model)}", flush=True)


if __name__ == "__main__":
    main()
