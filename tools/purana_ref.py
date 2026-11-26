"""
purana_ref.py - reference (slow, simple, independent) runner for .prna models, in PyTorch fp32.

Shares no code with the official LittleBit repo: it only reads the .prna file. It is the
"golden" implementation the C++ engine will be tested against.

usage:
  python purana_ref.py MODEL.prna --tokens eval_ids.npy [--seqlen 2048]     # perplexity
  python purana_ref.py MODEL.prna --tokens ids.npy --dump-logits out.npy     # first window logits
"""
import argparse, math, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prna


class LBLinear:
    """sum over paths of ((((x*g) @ V^T) * l) @ U^T) * h  + bias   (paper Eq. 5)"""
    def __init__(self, T, name, dev):
        self.paths = []
        p = 0
        while f"{name}.p{p}.Vp" in T:
            h, g, l = (torch.from_numpy(np.array(T[f"{name}.p{p}.{k}"])).to(dev) for k in "hgl")
            r, din, dout = l.numel(), g.numel(), h.numel()
            V = torch.from_numpy(prna.unpack_signs(np.array(T[f"{name}.p{p}.Vp"]), din)).to(dev)          # (r, in)
            U = torch.from_numpy(prna.unpack_signs(np.array(T[f"{name}.p{p}.UpT"]).T.copy(), r)).to(dev)  # (out, r)
            self.paths.append((U, V, h, g, l)); p += 1
        b = T.get(f"{name}.bias")
        self.bias = torch.from_numpy(np.array(b)).to(dev) if b is not None else None

    def __call__(self, x):
        y = 0
        for U, V, h, g, l in self.paths:
            y = y + (((x * g) @ V.T) * l) @ U.T * h
        return y + self.bias if self.bias is not None else y


class OPT:
    def __init__(self, meta, T, dev="cpu"):
        f = lambda k: torch.from_numpy(np.array(T[k]).astype(np.float32)).to(dev)
        self.m, self.dev = meta, dev
        self.nl, self.d, self.nh = meta["opt.n_layer"], meta["opt.n_embd"], meta["opt.n_head"]
        self.eps, self.off = meta["opt.ln_eps"], meta["opt.pos_offset"]
        assert meta["opt.act"] == "relu", meta["opt.act"]
        self.tok, self.pos = f("tok_embd"), f("pos_embd")
        self.head = f("lm_head") if "lm_head" in T else self.tok
        self.layers = []
        for i in range(self.nl):
            b = f"blk.{i}"
            self.layers.append(dict(
                ln1=(f(f"{b}.ln1.w"), f(f"{b}.ln1.b")), ln2=(f(f"{b}.ln2.w"), f(f"{b}.ln2.b")),
                **{k: LBLinear(T, f"{b}.{k}", dev) for k in ("q", "k", "v", "o", "fc1", "fc2")}))
        self.lnf = (f("ln_f.w"), f("ln_f.b"))

    def ln(self, x, wb):
        return F.layer_norm(x, (self.d,), wb[0], wb[1], self.eps)

    @torch.no_grad()
    def forward(self, ids):                       # ids (B, T) -> logits (B, T, vocab)
        B, Tn = ids.shape
        hd = self.d // self.nh
        x = self.tok[ids] + self.pos[torch.arange(Tn, device=self.dev) + self.off]
        mask = torch.full((Tn, Tn), float("-inf"), device=self.dev).triu(1)
        for L in self.layers:
            h = self.ln(x, L["ln1"])
            q = (L["q"](h) * hd ** -0.5).view(B, Tn, self.nh, hd).transpose(1, 2)
            k = L["k"](h).view(B, Tn, self.nh, hd).transpose(1, 2)
            v = L["v"](h).view(B, Tn, self.nh, hd).transpose(1, 2)
            att = torch.softmax(q @ k.transpose(-1, -2) + mask, -1) @ v
            x = x + L["o"](att.transpose(1, 2).reshape(B, Tn, self.d))
            h = self.ln(x, L["ln2"])
            x = x + L["fc2"](torch.relu(L["fc1"](h)))
        return self.ln(x, self.lnf) @ self.head.T


def perplexity(model, ids, seqlen):
    """Same protocol as the official eval.py: non-overlapping windows of seqlen, mean NLL over seqlen-1 targets."""
    n = ids.numel() // seqlen
    nll = 0.0
    for i in range(n):
        w = ids[i * seqlen:(i + 1) * seqlen].view(1, -1).to(model.dev)
        lg = model.forward(w)[0, :-1]
        nll += F.cross_entropy(lg.float(), w[0, 1:], reduction="sum").item()
    return math.exp(nll / (n * (seqlen - 1))), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model"); ap.add_argument("--tokens", required=True)
    ap.add_argument("--seqlen", type=int, default=None)
    ap.add_argument("--dump-logits", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    meta, T = prna.read(a.model)
    if meta["general.arch"] != "opt":
        sys.exit(f"arch {meta['general.arch']} not supported")
    m = OPT(meta, T, a.device)
    ids = torch.from_numpy(np.load(a.tokens).astype(np.int64)).view(-1)
    seqlen = a.seqlen or meta["opt.n_ctx"]
    if a.dump_logits:
        np.save(a.dump_logits, m.forward(ids[:seqlen].view(1, -1).to(a.device))[0].float().cpu().numpy())
        print(f"saved logits of the first {seqlen} tokens -> {a.dump_logits}")
        return
    ppl, n = perplexity(m, ids, seqlen)
    print(f"[purana_ref] {os.path.basename(a.model)}: perplexity {ppl:.4f} over {n} windows of {seqlen}")
    if a.out_json:
        import json
        json.dump({"model": a.model, "wikitext2_ppl": ppl, "windows": n}, open(a.out_json, "w"))


if __name__ == "__main__":
    main()
