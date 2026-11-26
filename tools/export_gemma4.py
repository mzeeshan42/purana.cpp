"""
export_gemma4.py - LittleBit Gemma 4 (E2B) checkpoint + Gemma 4 GGUF -> one Purana .prna file.

From the LittleBit checkpoint (Kaggle export, official packed format): every LittleBit linear, all norms, layer scalars.
From the GGUF (the parts LittleBit does not train): token embedding / tied head (Q4_K -> fp16; purana quantizes it
to q8/q4 at load), the per-layer embedding table (Q5_K bytes copied as they are; purana dequantizes one row per token
on the CPU), tokenizer pieces + merges. RoPE inverse frequencies come from the Hugging Face config code (exact).

Optional test files (--tests DIR): WikiText-2 test ids (.npy) and reference logits for a short text, both from
tools/gemma4_ref.py's maths (used by purana --tok-test / --check-logits).

usage: python tools/export_gemma4.py CKPT_DIR GGUF OUT.prna [--tests DIR]
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prna
from export_official import load_safetensors, to_np, export_linear

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("gguf"); ap.add_argument("out")
args = ap.parse_args()

import torch
from gguf import GGUFReader
from gguf.quants import dequantize
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

cfg = Gemma4TextConfig.from_dict(json.load(open(os.path.join(args.ckpt, "config.json"))))
lbc = json.load(open(os.path.join(args.ckpt, "littlebit_config.json")))
sd = load_safetensors(args.ckpt)
R = GGUFReader(args.gguf)
GT = {t.name: t for t in R.tensors}
gf = lambda k: R.fields[k].contents()

NL, D = cfg.num_hidden_layers, cfg.hidden_size
first_shared = NL - cfg.num_kv_shared_layers
types = [0 if t == "sliding_attention" else 1 for t in cfg.layer_types]     # 0 sliding, 1 full
# the layer whose K/V each shared layer reuses: the last non-shared layer of the same type
src = []
for i in range(NL):
    if i < first_shared: src.append(i)
    else: src.append(max(j for j in range(first_shared) if types[j] == types[i]))
hd = [cfg.per_layer_config[i].head_dim for i in range(NL)]
assert all(cfg.per_layer_config[i].num_key_value_heads == 1 for i in range(NL)), "only 1 KV head supported"

meta = {
    "general.arch": "gemma4", "general.source": lbc.get("model_id", "?"),
    "gemma4.n_layer": NL, "gemma4.n_embd": D, "gemma4.n_head": cfg.num_attention_heads,
    "gemma4.n_ff": cfg.intermediate_size, "gemma4.n_ctx": cfg.max_position_embeddings,
    "gemma4.sliding_window": cfg.sliding_window, "gemma4.ple_dim": cfg.hidden_size_per_layer_input,
    "gemma4.layer_type": types, "gemma4.head_dim": hd, "gemma4.kv_src": src,
    "gemma4.rms_eps": float(cfg.rms_norm_eps), "gemma4.softcap": float(cfg.final_logit_softcapping),
    "gemma4.embed_scale": float(np.float16(D ** 0.5)),      # the student was trained with an fp16 embedding
    "littlebit.eff_bit": float(lbc["eff_bit"]), "littlebit.eff_bit_actual": float(lbc["bits_per_weight"]),
    "littlebit.train_tokens": int(lbc.get("train_tokens", 0)),
}
T = {}

# ---- LittleBit linears + norms
lb_bytes = 0
def lin(prefix, name):
    export_linear(sd, prefix, T, name)

lin("model.per_layer_model_projection", "ple_proj")
T["ple_proj_norm"] = to_np(sd["model.per_layer_projection_norm.weight"])
for i in range(NL):
    p, b = f"model.layers.{i}.", f"blk.{i}."
    lin(p + "self_attn.q_proj", b + "q")
    if i < first_shared:
        lin(p + "self_attn.k_proj", b + "k"); lin(p + "self_attn.v_proj", b + "v")
        T[b + "k_norm"] = to_np(sd[p + "self_attn.k_norm.weight"])
    T[b + "q_norm"] = to_np(sd[p + "self_attn.q_norm.weight"])
    lin(p + "self_attn.o_proj", b + "o")
    lin(p + "mlp.gate_proj", b + "gate"); lin(p + "mlp.up_proj", b + "up"); lin(p + "mlp.down_proj", b + "down")
    lin(p + "per_layer_input_gate", b + "ple_gate"); lin(p + "per_layer_projection", b + "ple_up")
    for k, n in (("input_layernorm", "attn_norm"), ("post_attention_layernorm", "post_attn_norm"),
                 ("pre_feedforward_layernorm", "ffn_norm"), ("post_feedforward_layernorm", "post_ffn_norm"),
                 ("post_per_layer_input_norm", "post_ple_norm")):
        T[b + n] = to_np(sd[p + k + ".weight"])
    T[b + "scalar"] = to_np(sd[p + "layer_scalar"]).reshape(1)
T["out_norm"] = to_np(sd["model.norm.weight"])

# ---- RoPE inverse frequencies (exact, from the HF code)
rope = Gemma4TextRotaryEmbedding(cfg)
T["rope.sliding"] = rope.sliding_attention_inv_freq.float().numpy()
T["rope.full"] = rope.full_attention_inv_freq.float().numpy()

# ---- tables from the GGUF
t = GT["token_embd.weight"]
E = dequantize(t.data, t.tensor_type).reshape(int(t.shape[1]), int(t.shape[0]))
assert E.shape == (cfg.vocab_size, D)
T["tok_embd"] = E.astype(np.float16); del E
t = GT["per_layer_token_embd.weight"]
assert t.tensor_type.name == "Q5_K" and int(t.shape[0]) == NL * cfg.hidden_size_per_layer_input
T["ple_table"] = np.asarray(t.data)                         # (vocab, row bytes) Q5_K blocks, copied as they are
meta["gemma4.ple_qtype"] = "q5_k"; meta["gemma4.ple_row_bytes"] = int(T["ple_table"].shape[1])

# ---- tokenizer: pieces (UTF-8), types, merges as id triples (left, right, merged) in rank order
toks, ttypes = gf("tokenizer.ggml.tokens"), gf("tokenizer.ggml.token_type")
vocab = {s: i for i, s in enumerate(toks)}
blob = [s.encode("utf-8") for s in toks]
T["tokenizer.bytes"] = np.frombuffer(b"".join(blob), np.uint8)
T["tokenizer.offsets"] = np.cumsum([0] + [len(b) for b in blob]).astype(np.uint32)
T["tokenizer.types"] = np.asarray(ttypes, np.uint8)
tri = []
for m in gf("tokenizer.ggml.merges"):
    a, b2 = m.split(" ")
    tri.append((vocab[a], vocab[b2], vocab[a + b2]))
T["tokenizer.merges3"] = np.asarray(tri, np.int32)
meta["tokenizer.model"] = "spm_bpe"
meta["tokenizer.bos_id"] = int(gf("tokenizer.ggml.bos_token_id"))
meta["tokenizer.eos_id"] = 1                                 # <eos>
meta["tokenizer.eot_id"] = int(gf("tokenizer.ggml.eos_token_id"))   # <turn|> ends a chat turn
for name in ("<|turn>", "<turn|>"):
    meta[f"tokenizer.id.{name}"] = vocab[name]

prna.write(args.out, meta, T)
print(f"wrote {args.out}: {os.path.getsize(args.out) / 2**30:.2f} GB | {len(tri)} merges | "
      f"LittleBit {lbc['bits_per_weight']:.4f} bits/weight, {lbc.get('train_tokens', 0) / 1e6:.1f}M training tokens")
