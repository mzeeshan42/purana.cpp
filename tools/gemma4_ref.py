"""
gemma4_ref.py - CPU reference runner for the LittleBit Gemma 4 E2B checkpoint (Kaggle export, ~27 MB),
with the parts the export does not contain taken from a local Gemma 4 E2B GGUF:
token embedding / tied head (Q4_K), per-layer embedding table (Q5_K, rows dequantized on demand), tokenizer, chat template.

It is the ground truth for the purana.cpp Gemma 4 port: same maths as the training script (Hugging Face Gemma4 modules,
LittleBit layers in fused form), no downloads.

usage:
  python tools/gemma4_ref.py CKPT_DIR GGUF --ppl-wiki 8          perplexity on the first N WikiText-2 test windows (2048)
  python tools/gemma4_ref.py CKPT_DIR GGUF --prompt "Explain what a CPU does, in two sentences." --n 48
  python tools/gemma4_ref.py CKPT_DIR GGUF --dump-ids "text" OUT.npz   token ids + logits of every position (for tests)
  python tools/gemma4_ref.py CKPT_DIR GGUF --save-wiki models/gemma4_wiki_ids.npy   ids for purana --ppl / --tok-test
  python tools/gemma4_ref.py CKPT_DIR GGUF --check-dump IDS.npy LOGITS.bin   compare purana --dump-logits output
"""
import argparse, copy, glob, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("gguf")
ap.add_argument("--ppl-wiki", type=int, default=0)
ap.add_argument("--prompt", default=None)
ap.add_argument("--n", type=int, default=48)
ap.add_argument("--dump-ids", nargs=2, default=None)
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--cpu-gen", choices=["fp32", "bf16"], default=None,
                help="greedy generation with a KV cache, timed (head in fp32 or bf16)")
ap.add_argument("--save-wiki", default=None, help="write WikiText-2 test ids as <bos>+2047 windows (.npy) and exit")
ap.add_argument("--check-dump", nargs=2, default=None, metavar=("IDS.npy", "LOGITS.bin"),
                help="compare purana --dump-logits output against this reference")
args = ap.parse_args()
if args.threads: torch.set_num_threads(args.threads)

from gguf import GGUFReader
from gguf.quants import dequantize
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import (Gemma4ForCausalLM, Gemma4TextRotaryEmbedding,
                                                        Gemma4TextScaledWordEmbedding)

T0 = time.time()
def log(*a): print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


# ------------------------------------------------------------------------------------------- GGUF parts
R = GGUFReader(args.gguf)
GT = {t.name: t for t in R.tensors}
gf = lambda k: R.fields[k].contents()


def gguf_matrix(name):
    t = GT[name]
    return dequantize(t.data, t.tensor_type).reshape(int(t.shape[1]), int(t.shape[0]))


class PLERows:
    """per-layer embedding rows, dequantized on demand from the GGUF (262144 x 8960 Q5_K stays on disk)"""
    def __init__(self, L, d):
        self.t, self.L, self.d = GT["per_layer_token_embd.weight"], L, d
        assert int(self.t.shape[0]) == L * d

    def __call__(self, ids):
        flat = ids.reshape(-1).numpy()
        rows = dequantize(np.ascontiguousarray(self.t.data[flat]), self.t.tensor_type).reshape(len(flat), -1)
        return (torch.from_numpy(rows).float() * self.d ** 0.5).view(*ids.shape, self.L, self.d)


def gguf_tokenizer():
    from tokenizers import Tokenizer, models, normalizers, decoders, AddedToken
    toks, merges, types = gf("tokenizer.ggml.tokens"), gf("tokenizer.ggml.merges"), gf("tokenizer.ggml.token_type")
    pairs = []
    for m in merges:
        a, b = m.split(" ")
        pairs.append((a, b))
    tk = Tokenizer(models.BPE(vocab={t: i for i, t in enumerate(toks)}, merges=pairs, unk_token="<unk>",
                              fuse_unk=True, byte_fallback=True))
    tk.normalizer = normalizers.Replace(" ", "▁")
    tk.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.ByteFallback(), decoders.Fuse()])
    tk.add_special_tokens([AddedToken(t, special=True, normalized=False) for t, ty in zip(toks, types) if ty in (3, 4)])
    return tk


def chat_prompt(text):
    import jinja2
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    def raise_exception(m): raise ValueError(m)
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda f: time.strftime(f)
    return env.from_string(gf("tokenizer.chat_template")).render(
        messages=[{"role": "user", "content": text}], add_generation_prompt=True, bos_token="<bos>", eos_token="<eos>")


# ------------------------------------------------------------------------------------------- LittleBit layers
def unpack(packed, shape):
    """official int32 words (rows, words), LSB first, bit 1 = -1 -> (rows, cols) float +-1"""
    rows, cols = shape
    w = packed.numpy().astype(np.int64).astype(np.uint32)
    b = (w[..., None] >> np.arange(32, dtype=np.uint32)) & 1
    return torch.from_numpy(1.0 - 2.0 * b.reshape(rows, -1)[:, :cols].astype(np.float32))


class LB(nn.Module):
    """y = (x @ Vs^T) @ Us^T, both paths (main + residual) concatenated, scales folded in (= fused_forward)"""
    def __init__(self, sd, p):
        super().__init__()
        Vs, Us = [], []
        for s in ["", "_R"] if f"{p}.U_R_packed" in sd else [""]:
            U = unpack(sd[f"{p}.U{s}_packed"], sd[f"{p}.U{s}_shape"].tolist())
            V = unpack(sd[f"{p}.V{s}_packed"], sd[f"{p}.V{s}_shape"].tolist())
            f = lambda k: sd[f"{p}.{k}{s}"].float()
            Vs.append(V * f("v2"))
            Us.append(U * (f("v1") * f("u2")) * f("u1").t())
        self.Vs = nn.Parameter(torch.cat(Vs, 0), requires_grad=False)
        self.Us = nn.Parameter(torch.cat(Us, 1), requires_grad=False)
        self.in_features, self.out_features = self.Vs.shape[1], self.Us.shape[0]

    def forward(self, x):
        return ((x.float() @ self.Vs.t()) @ self.Us.t()).to(x.dtype)


# ------------------------------------------------------------------------------------------- model
def load_model():
    from safetensors.torch import load_file
    cfg = Gemma4TextConfig.from_dict(json.load(open(os.path.join(args.ckpt, "config.json"))))
    sd = load_file(os.path.join(args.ckpt, "model.safetensors"))
    lb = sorted({k.rsplit(".", 1)[0] for k in sd if k.endswith(".U_packed")})
    plain = {k: v.float() for k, v in sd.items() if not any(k.startswith(p + ".") for p in lb)}
    c = copy.deepcopy(cfg); c.vocab_size_per_layer_input = 1
    with torch.device("meta"):
        m = Gemma4ForCausalLM(c)
    for p in lb:                                                     # swap the LittleBit linears in
        parent, name = p.rsplit(".", 1)
        setattr(m.get_submodule(parent), name, LB(sd, p))
    E = torch.from_numpy(gguf_matrix("token_embd.weight"))
    assert E.shape == (cfg.vocab_size, cfg.hidden_size), E.shape
    plain["model.embed_tokens.weight"] = E
    missing, unexpected = m.load_state_dict(plain, strict=False, assign=True)
    missing = [k for k in missing if k not in ("lm_head.weight", "model.embed_tokens_per_layer.weight")
               and not any(k.startswith(p + ".") for p in lb)]
    unexpected = [k for k in unexpected if not any(s in k for s in (".k_proj.", ".v_proj.", ".k_norm.", ".v_norm."))]
    assert not missing and not unexpected, f"missing {missing[:5]} unexpected {unexpected[:5]}"
    m.lm_head.weight = m.model.embed_tokens.weight
    m.model.embed_tokens_per_layer.weight = nn.Parameter(
        torch.zeros(1, cfg.num_hidden_layers * cfg.hidden_size_per_layer_input), requires_grad=False)
    m.model.rotary_emb = Gemma4TextRotaryEmbedding(c)
    for mod in m.modules():
        if isinstance(mod, Gemma4TextScaledWordEmbedding):
            mod.embed_scale = torch.tensor(float(np.float16(mod.scalar_embed_scale)))   # fp16 as in training
    bad = [n for n, t in list(m.named_parameters()) + list(m.named_buffers()) if t.is_meta]
    assert not bad, f"still on meta: {bad[:5]}"
    m.config.use_cache = False
    log(f"model: {len(lb)} LittleBit layers, embedding {tuple(E.shape)} from GGUF")
    return m.eval(), cfg


@torch.no_grad()
def logits(m, ids, ple):
    emb = m.model.embed_tokens(ids)
    h = m.model(inputs_embeds=emb, per_layer_inputs=ple(ids), use_cache=False).last_hidden_state[0]
    cap = m.config.final_logit_softcapping
    out = []
    for i in range(0, h.shape[0], 256):
        z = h[i:i + 256] @ m.lm_head.weight.t()
        out.append(torch.tanh(z / cap) * cap)
    return torch.cat(out)


def wiki_ids(tk):
    import pyarrow.parquet as pq
    f = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/*/"
                                     "wikitext-2-raw-v1/test-00000-of-00001.parquet"))[0]
    return tk.encode("\n\n".join(pq.read_table(f).column("text").to_pylist()), add_special_tokens=False).ids


def main():
    tk = gguf_tokenizer()
    BOS = int(gf("tokenizer.ggml.bos_token_id"))
    if args.save_wiki:      # windows of [<bos> + 2047 tokens], concatenated (purana --ppl with --ctx 2048)
        ids = wiki_ids(tk); n = len(ids) // 2047
        w = np.concatenate([np.full((n, 1), BOS), np.asarray(ids[:n * 2047]).reshape(n, 2047)], 1)
        np.save(args.save_wiki, w.reshape(-1).astype(np.int32))
        np.save(args.save_wiki.replace(".npy", "_raw.npy"), np.asarray(ids, np.int32))
        log(f"saved {n} windows -> {args.save_wiki} (+ raw ids)")
        return
    m, cfg = load_model()
    ple = PLERows(cfg.num_hidden_layers, cfg.hidden_size_per_layer_input)
    if args.check_dump:     # compare purana --dump-logits output (float32, positions x vocab) with this reference
        ids_path, dump = args.check_dump
        ids = np.load(ids_path).astype(np.int64)
        got = np.memmap(dump, dtype=np.float32, mode="r").reshape(-1, cfg.vocab_size)
        n = got.shape[0]
        z = logits(m, torch.from_numpy(ids[None, :n]), ple).numpy()
        d = np.abs(z - got)
        nll = lambda L: -(torch.log_softmax(torch.from_numpy(np.array(L[:-1])), -1)
                          .gather(1, torch.from_numpy(ids[1:n])[:, None])).squeeze(1).numpy()
        a, b = nll(z), nll(got)
        print(f"positions {n}: max |logit diff| {d.max():.4f} (mean {d.mean():.5f}) | same argmax "
              f"{(z.argmax(1) == got.argmax(1)).mean() * 100:.2f}% | PPL ref {math.exp(a.mean()):.3f} "
              f"purana {math.exp(b.mean()):.3f} | worst position {int(d.max(1).argmax())}")
        for lo, hi in ((0, 64), (64, 512), (512, n)):
            if hi > lo: print(f"  positions {lo}-{hi}: max |logit diff| {d[lo:hi].max():.4f}")
        return
    if args.ppl_wiki:
        ids = wiki_ids(tk)
        log(f"wikitext-2 test: {len(ids)} tokens")
        L = 2048; nll = n = 0
        for w in range(args.ppl_wiki):
            win = torch.tensor([[BOS] + ids[w * (L - 1):(w + 1) * (L - 1)]])
            z = logits(m, win, ple)
            nll += F.cross_entropy(z[:-1], win[0, 1:], reduction="sum").item(); n += L - 1
            log(f"window {w + 1}/{args.ppl_wiki}: running PPL {math.exp(nll / n):.3f}")
        print(f"WIKI PPL ({args.ppl_wiki} windows x {L}): {math.exp(nll / n):.3f}")
    if args.cpu_gen:        # token-by-token generation with a KV cache (speed test on the CPU)
        from transformers import DynamicCache
        p = chat_prompt(args.prompt or "Explain what a CPU does, in two sentences.")
        ids = tk.encode(p, add_special_tokens=False).ids
        if ids[0] != BOS: ids = [BOS] + ids
        E = m.lm_head.weight
        Eh = E.to(torch.bfloat16) if args.cpu_gen == "bf16" else E
        cap = m.config.final_logit_softcapping
        cache = DynamicCache(config=m.config)
        def fwd(tok_ids, pos0):
            t = torch.tensor([tok_ids])
            pos = torch.arange(pos0, pos0 + len(tok_ids))[None]
            h = m.model(inputs_embeds=m.model.embed_tokens(t), per_layer_inputs=ple(t), cache=cache, use_cache=True,
                        position_ids=pos).last_hidden_state[0, -1]
            z = (h.to(Eh.dtype) @ Eh.t()).float()
            return torch.tanh(z / cap) * cap
        with torch.no_grad():
            t0 = time.time(); z = fwd(ids, 0); tp = time.time() - t0
            out, t0 = [], time.time()
            for i in range(args.n):
                tok = int(z.argmax()); out.append(tok)
                if tok in (1, int(gf("tokenizer.ggml.eos_token_id"))): break
                z = fwd([tok], len(ids) + i)
            tg = time.time() - t0
        print(f"CPU ({torch.get_num_threads()} threads, head {args.cpu_gen}): prompt {len(ids)} tokens in {tp:.2f}s | "
              f"generated {len(out)} tokens in {tg:.2f}s = {len(out) / tg:.1f} tok/s")
        print("SAMPLE:", repr(tk.decode(out, skip_special_tokens=False)))
        return
    if args.prompt is not None:
        p = chat_prompt(args.prompt)
        ids = tk.encode(p, add_special_tokens=False).ids
        if ids[0] != BOS: ids = [BOS] + ids
        log(f"prompt {len(ids)} tokens: {p!r}")
        eos = {int(gf("tokenizer.ggml.eos_token_id")), 1}
        out = []
        for _ in range(args.n):
            z = logits(m, torch.tensor([ids + out]), ple)[-1]
            t = int(z.argmax()); out.append(t)
            if t in eos: break
        print("SAMPLE:", repr(tk.decode(out, skip_special_tokens=False)))
    if args.dump_ids:
        text, path = args.dump_ids
        ids = [BOS] + tk.encode(text, add_special_tokens=False).ids
        z = logits(m, torch.tensor([ids]), ple)
        np.savez(path, ids=np.array(ids, np.int32), logits=z.numpy().astype(np.float32))
        log(f"dumped {len(ids)} positions to {path}")


main()
