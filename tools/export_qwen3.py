"""
export_qwen3.py - LittleBit Qwen3 checkpoint (official packed format, e.g. DaddyDevam/littlebit-qwen3-0.6b or
LittleBitLLM/littlebit-qwen3-8b-0.55bpw) -> one Purana .prna file.

Everything comes from the checkpoint folder: LittleBit linears, norms, the (tied) token embedding as fp16
(purana quantizes it to q8/q4 at load), tokenizer.json (byte-level BPE + merges, special tokens).
RoPE inverse frequencies are computed here (rotate-half, theta from the config).

usage: python tools/export_qwen3.py CKPT_DIR OUT.prna
"""
import argparse, json, os, sys, tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prna
from export_official import load_safetensors, to_np, export_linear, tokenizer_tensors
from add_merges import merge_pairs

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("out")
args = ap.parse_args()

cfg = json.load(open(os.path.join(args.ckpt, "config.json")))
assert cfg["model_type"] == "qwen3", cfg["model_type"]
lbp = os.path.join(args.ckpt, "littlebit_config.json")
lbc = json.load(open(lbp)) if os.path.exists(lbp) else {}
sd = load_safetensors(args.ckpt)

NL, D, HD = cfg["num_hidden_layers"], cfg["hidden_size"], cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
theta = (cfg.get("rope_parameters") or {}).get("rope_theta", cfg.get("rope_theta", 1e6))
assert (cfg.get("rope_parameters") or {}).get("rope_type", "default") == "default", "only plain RoPE supported"
assert cfg.get("tie_word_embeddings", False) or "lm_head.weight" not in sd or True

T, linfo = {}, []
T["tok_embd"] = to_np(sd["model.embed_tokens.weight"], np.float16)
if not cfg.get("tie_word_embeddings", False):
    sys.exit("untied output head: not supported yet (all LittleBit Qwen3 releases checked so far are tied or 0.6B)")
for i in range(NL):
    p, b = f"model.layers.{i}.", f"blk.{i}."
    for short, sub in (("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"),
                       ("o", "self_attn.o_proj"), ("gate", "mlp.gate_proj"), ("up", "mlp.up_proj"), ("down", "mlp.down_proj")):
        linfo.append(export_linear(sd, p + sub, T, b + short))
    T[b + "attn_norm"] = to_np(sd[p + "input_layernorm.weight"])
    T[b + "ffn_norm"] = to_np(sd[p + "post_attention_layernorm.weight"])
    T[b + "q_norm"] = to_np(sd[p + "self_attn.q_norm.weight"])
    T[b + "k_norm"] = to_np(sd[p + "self_attn.k_norm.weight"])
T["out_norm"] = to_np(sd["model.norm.weight"])
T["rope.inv"] = (1.0 / theta ** (np.arange(0, HD, 2, dtype=np.float64) / HD)).astype(np.float32)

bits = sum(n_p * (r * (o + i) + 16 * (o + i + r)) for o, i, r, n_p in linfo)
params = sum(o * i for o, i, r, n_p in linfo)
meta = {
    "general.arch": "qwen3", "general.source": cfg.get("_name_or_path", "?"),
    "qwen3.n_layer": NL, "qwen3.n_embd": D, "qwen3.n_head": cfg["num_attention_heads"],
    "qwen3.n_kv_head": cfg["num_key_value_heads"], "qwen3.head_dim": HD, "qwen3.n_ff": cfg["intermediate_size"],
    "qwen3.n_ctx": min(int(cfg["max_position_embeddings"]), 32768), "qwen3.rms_eps": float(cfg["rms_norm_eps"]),
    "qwen3.rope_theta": float(theta),
    "littlebit.paths": linfo[0][3], "littlebit.eff_bit_target": float(lbc.get("eff_bit", -1)),
    "littlebit.eff_bit_actual": bits / params, "littlebit.quant_func": str(lbc.get("quant_func", "?")),
}

# ---- tokenizer: byte-level BPE (GPT-2 byte mapping), Qwen2 pre-tokenizer, merges from tokenizer.json
tm, tt = tokenizer_tensors(args.ckpt); meta.update(tm); T.update(tt)
tj = json.load(open(os.path.join(args.ckpt, "tokenizer.json"), encoding="utf-8"))
with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
    for m in tj["model"]["merges"]:
        f.write((m if isinstance(m, str) else " ".join(m)) + "\n")
    mpath = f.name
T["tokenizer.merges"], skipped = merge_pairs(meta, T, mpath); os.unlink(mpath)
vocab = {**tj["model"]["vocab"], **{a["content"]: a["id"] for a in tj.get("added_tokens", [])}}
meta["tokenizer.pre"] = "qwen2"
meta["tokenizer.bos_id"] = int(cfg.get("bos_token_id") or vocab["<|endoftext|>"])     # only used as a dummy first token
meta["tokenizer.eos_id"] = vocab["<|endoftext|>"]
meta["tokenizer.eot_id"] = vocab["<|im_end|>"]
for name in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
    if name in vocab: meta[f"tokenizer.id.{name}"] = vocab[name]

prna.write(args.out, meta, T)
print(f"wrote {args.out}: {os.path.getsize(args.out) / 2**20:.0f} MB | {NL} layers, d={D}, heads {cfg['num_attention_heads']}/"
      f"{cfg['num_key_value_heads']} x {HD} | LittleBit {bits / params:.4f} bits/weight | {len(T['tokenizer.merges'])} merges "
      f"({skipped} skipped)")
