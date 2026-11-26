"""
make_random_opt.py - write a RANDOM-weight OPT-shaped LittleBit .prna, for speed tests of bigger models.

The output is garbage text, but every tensor has the exact shape a real converted model would have, so
the engine does exactly the same work. Ranks follow the official LittleBit code: r from the bits-per-weight
formula (paper App. D), floored to a multiple of 8. Tokenizer tensors are copied from an existing .prna.

usage: python tools/make_random_opt.py OUT.prna --layers 24 --d 2048 --ff 8192 --heads 32 --bpw 1.0
                                       [--tokenizer-from models/opt125m_1.0_c4wiki.prna]
"""
import argparse, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prna


def rank(dout, din, b):
    r = (b * dout * din - 32 * (dout + din)) / (2 * (dout + din) + 32)
    return max(8, int(r) // 8 * 8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, default=24); ap.add_argument("--d", type=int, default=2048)
    ap.add_argument("--ff", type=int, default=8192); ap.add_argument("--heads", type=int, default=32)
    ap.add_argument("--vocab", type=int, default=50272); ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--bpw", type=float, default=1.0)
    ap.add_argument("--tokenizer-from", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    D, F = a.d, a.ff
    T = {"tok_embd": (rng.standard_normal((a.vocab, D), np.float32) * 0.02).astype(np.float16),
         "pos_embd": (rng.standard_normal((a.ctx + 2, D), np.float32) * 0.02).astype(np.float16)}
    bits = params = 0

    def lin(name, dout, din):
        nonlocal bits, params
        r = rank(dout, din, a.bpw)
        for p in range(2):
            T[f"{name}.p{p}.Vp"] = rng.integers(0, 2**32, (r, din // 32), dtype=np.uint32)
            T[f"{name}.p{p}.UpT"] = rng.integers(0, 2**32, ((r + 31) // 32, dout), dtype=np.uint32)
            T[f"{name}.p{p}.h"] = np.full(dout, 0.05, np.float32)
            T[f"{name}.p{p}.g"] = np.full(din, 0.05, np.float32)
            T[f"{name}.p{p}.l"] = np.full(r, 0.05, np.float32)
        T[f"{name}.bias"] = np.zeros(dout, np.float32)
        bits += 2 * (r * (dout + din) + 16 * (dout + din + r)); params += dout * din

    for i in range(a.layers):
        b = f"blk.{i}."
        for k in ("ln1", "ln2"):
            T[b + k + ".w"] = np.ones(D, np.float32); T[b + k + ".b"] = np.zeros(D, np.float32)
        for k in "qkvo":
            lin(b + k, D, D)
        lin(b + "fc1", F, D); lin(b + "fc2", D, F)
    T["ln_f.w"] = np.ones(D, np.float32); T["ln_f.b"] = np.zeros(D, np.float32)
    meta = {"general.arch": "opt", "general.source": "random weights (speed test only)",
            "opt.n_layer": a.layers, "opt.n_embd": D, "opt.n_head": a.heads, "opt.n_ff": F, "opt.n_vocab": a.vocab,
            "opt.n_ctx": a.ctx, "opt.pos_offset": 2, "opt.ln_eps": 1e-5, "opt.act": "relu", "opt.tied_head": 1,
            "littlebit.paths": 2, "littlebit.eff_bit_target": a.bpw, "littlebit.eff_bit_actual": bits / params,
            "littlebit.quant_func": "random"}
    if a.tokenizer_from:
        m2, t2 = prna.read(a.tokenizer_from)
        for k in ("tokenizer.model", "tokenizer.bos_id", "tokenizer.eos_id"):
            meta[k] = m2[k]
        for k in ("tokenizer.bytes", "tokenizer.offsets", "tokenizer.merges"):
            if k in t2: T[k] = np.array(t2[k])
    prna.write(a.out, meta, T)
    print(f"wrote {a.out}: {os.path.getsize(a.out) / 2**20:.0f} MB | {params / 1e9:.2f}B LittleBit params at "
          f"{bits / params:.4f} bits/weight = {bits / 8 / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
