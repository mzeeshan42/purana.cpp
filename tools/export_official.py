"""
export_official.py - convert a checkpoint written by Samsung's official LittleBit code
(github.com/SamsungLabs/LittleBit, main.py save_artifacts) into a Purana .prna file.

Official layer (quantization/modules/littlebit.py):
  U (out, r), V (r, in)   stored packed: int32 words, LSB first, bit 1 = -1, bit 0 = +1
  u1 (1,out) = h, v2 (1,in) = g, latent scale l = v1 * u2 (each (1,r))
  y = ((((x * v2) @ sign(V)^T) * (v1*u2)) @ sign(U)^T) * u1  (+ residual path *_R) + bias
Purana layer: Vp (r, in/32) and UpT (ceil(r/32), out) uint32 with bit 1 = +1; h, g, l float32.

Supported architectures: opt.
usage: python export_official.py CHECKPOINT_DIR OUT.prna [--tokenizer MODEL_ID_OR_DIR]
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prna


def load_safetensors(d):
    from safetensors.torch import load_file as load_pt   # bf16 is not a numpy dtype -> go through torch
    idx = os.path.join(d, "model.safetensors.index.json")
    files = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else ["model.safetensors"]
    sd = {}
    for f in files:
        for k, v in load_pt(os.path.join(d, f)).items():
            sd[k] = v
    return sd


def to_np(t, dtype=np.float32):
    import torch
    if t.dtype == torch.bfloat16:
        t = t.float()
    return t.cpu().numpy().astype(dtype)


def official_unpack(packed, shape):
    """official int32 words (rows, words), LSB first, bit 1 = -1  ->  (rows, cols) float +-1"""
    rows, cols = shape
    w = to_np(packed, np.int64).astype(np.uint32)
    b = (w[..., None] >> np.arange(32, dtype=np.uint32)) & 1
    return 1.0 - 2.0 * b.reshape(rows, -1)[:, :cols].astype(np.float32)


def export_linear(sd, prefix, out, name):
    """Write one official LittleBitLinear into Purana tensors. Returns (dout, din, r, n_paths)."""
    suffixes = [""] + (["_R"] if f"{prefix}.U_R_packed" in sd else [])
    for p, s in enumerate(suffixes):
        U = official_unpack(sd[f"{prefix}.U{s}_packed"], tuple(sd[f"{prefix}.U{s}_shape"].tolist()))   # (out, r)
        V = official_unpack(sd[f"{prefix}.V{s}_packed"], tuple(sd[f"{prefix}.V{s}_shape"].tolist()))   # (r, in)
        h = to_np(sd[f"{prefix}.u1{s}"]).reshape(-1)
        g = to_np(sd[f"{prefix}.v2{s}"]).reshape(-1)
        l = (to_np(sd[f"{prefix}.v1{s}"]) * to_np(sd[f"{prefix}.u2{s}"])).reshape(-1)
        dout, r = U.shape; din = V.shape[1]
        assert V.shape[0] == r and h.size == dout and g.size == din and l.size == r
        out[f"{name}.p{p}.Vp"] = prna.pack_signs(V)                         # (r, ceil(in/32))
        out[f"{name}.p{p}.UpT"] = np.ascontiguousarray(prna.pack_signs(U).T)  # (ceil(r/32), out)
        out[f"{name}.p{p}.h"], out[f"{name}.p{p}.g"], out[f"{name}.p{p}.l"] = h, g, l
    if f"{prefix}.bias" in sd:
        out[f"{name}.bias"] = to_np(sd[f"{prefix}.bias"]).reshape(-1)
    return dout, din, r, len(suffixes)


def tokenizer_tensors(tok_src):
    """raw bytes of every token (byte-level BPE) -> blob + offsets, plus BPE merges as text."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_src)
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    byte_of = {chr(c): b for b, c in zip(bs, cs)}
    vocab = tok.get_vocab()
    nv = max(vocab.values()) + 1
    toks = [b""] * nv
    for s, i in vocab.items():
        try: toks[i] = bytes(byte_of[c] for c in s)
        except KeyError: toks[i] = s.encode("utf-8")
    offs = np.zeros(nv + 1, np.uint32); offs[1:] = np.cumsum([len(t) for t in toks])
    meta = {"tokenizer.model": "gpt2-bpe", "tokenizer.bos_id": int(tok.bos_token_id if tok.bos_token_id is not None else -1),
            "tokenizer.eos_id": int(tok.eos_token_id if tok.eos_token_id is not None else -1)}
    return meta, {"tokenizer.bytes": np.frombuffer(b"".join(toks), np.uint8).copy(), "tokenizer.offsets": offs}


def export_opt(sd, cfg, lbcfg):
    assert cfg.get("do_layer_norm_before", True), "OPT-350m style (post-LN) is not supported yet"
    assert cfg.get("word_embed_proj_dim", cfg["hidden_size"]) == cfg["hidden_size"], "project_in/out not supported"
    pre = "model.decoder"
    T, linfo = {}, []
    T["tok_embd"] = to_np(sd[f"{pre}.embed_tokens.weight"], np.float16)
    T["pos_embd"] = to_np(sd[f"{pre}.embed_positions.weight"], np.float16)
    for i in range(cfg["num_hidden_layers"]):
        L = f"{pre}.layers.{i}"
        T[f"blk.{i}.ln1.w"] = to_np(sd[f"{L}.self_attn_layer_norm.weight"])
        T[f"blk.{i}.ln1.b"] = to_np(sd[f"{L}.self_attn_layer_norm.bias"])
        T[f"blk.{i}.ln2.w"] = to_np(sd[f"{L}.final_layer_norm.weight"])
        T[f"blk.{i}.ln2.b"] = to_np(sd[f"{L}.final_layer_norm.bias"])
        for short, sub in [("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"),
                           ("o", "self_attn.out_proj"), ("fc1", "fc1"), ("fc2", "fc2")]:
            linfo.append(export_linear(sd, f"{L}.{sub}", T, f"blk.{i}.{short}"))
    T["ln_f.w"] = to_np(sd[f"{pre}.final_layer_norm.weight"])
    T["ln_f.b"] = to_np(sd[f"{pre}.final_layer_norm.bias"])
    if "lm_head.weight" in sd and not cfg.get("tie_word_embeddings", True):
        T["lm_head"] = to_np(sd["lm_head.weight"], np.float16)
    bits = sum(n_p * (r * (o + i) + 16 * (o + i + r)) for o, i, r, n_p in linfo)
    params = sum(o * i for o, i, r, n_p in linfo)
    meta = {
        "general.arch": "opt", "general.source": "SamsungLabs/LittleBit official checkpoint",
        "opt.n_layer": cfg["num_hidden_layers"], "opt.n_embd": cfg["hidden_size"], "opt.n_head": cfg["num_attention_heads"],
        "opt.n_ff": cfg["ffn_dim"], "opt.n_vocab": cfg["vocab_size"], "opt.n_ctx": cfg["max_position_embeddings"],
        "opt.pos_offset": 2, "opt.ln_eps": 1e-5, "opt.act": cfg.get("activation_function", "relu"),
        "opt.tied_head": int("lm_head" not in T),
        "littlebit.paths": linfo[0][3], "littlebit.eff_bit_target": float(lbcfg.get("eff_bit", -1)),
        "littlebit.eff_bit_actual": bits / params, "littlebit.quant_func": str(lbcfg.get("quant_func", "?")),
    }
    return meta, T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("out")
    ap.add_argument("--tokenizer", default=None, help="tokenizer dir/id (default: the checkpoint dir)")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.ckpt, "config.json")))
    lbp = os.path.join(a.ckpt, "littlebit_config.json")
    lbcfg = json.load(open(lbp)) if os.path.exists(lbp) else {}
    sd = load_safetensors(a.ckpt)
    if cfg["model_type"] != "opt":
        sys.exit(f"architecture {cfg['model_type']} not supported yet (only opt)")
    meta, T = export_opt(sd, cfg, lbcfg)
    try:
        tm, tt = tokenizer_tensors(a.tokenizer or a.ckpt); meta.update(tm); T.update(tt)
    except Exception as e:
        print(f"(no tokenizer exported: {type(e).__name__}: {e})")
    if "tokenizer.bytes" in T:          # BPE merge table -> exact tokenization in the C++ engine
        try:
            from add_merges import merge_pairs
            src = a.tokenizer or a.ckpt
            mp = os.path.join(src, "merges.txt")
            if not os.path.exists(mp):
                from huggingface_hub import hf_hub_download
                mp = hf_hub_download(src, "merges.txt")
            T["tokenizer.merges"], skipped = merge_pairs(meta, T, mp)
            print(f"tokenizer: {len(T['tokenizer.merges'])} BPE merges ({skipped} skipped)")
        except Exception as e:
            print(f"(no BPE merges exported: {type(e).__name__}: {e})")
    prna.write(a.out, meta, T)
    lb_bytes = sum(v.nbytes for k, v in T.items() if ".p0." in k or ".p1." in k)
    print(f"wrote {a.out}: {os.path.getsize(a.out) / 2**20:.1f} MB | LittleBit layers {lb_bytes / 2**20:.2f} MB | "
          f"eff. bits {meta['littlebit.eff_bit_actual']:.4f} (target {meta['littlebit.eff_bit_target']})")


if __name__ == "__main__":
    main()
