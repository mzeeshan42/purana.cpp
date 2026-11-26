"""
Export a trained LittleBit Pythia-14M (.pt from littlebit_qat.py) into one binary file for the C++ engine.

usage: python export_lbit.py [bpw ...]          default: 2.0 1.0 0.7
writes pythia14m_<bpw>.lbit  and  eval_tokens.bin (WikiText-2 test, 6 x 512 token ids)

.lbit layout (little-endian):
  "LBIT" | int32 version=1 | int32 D, NH, NL, ROT, VOCAB | float eps, rope_base
  float  embed[VOCAB*D]
  per layer: float ln1_w[D], ln1_b[D], ln2_w[D], ln2_b[D]
             4 linears (qkv, attn-out, mlp-up, mlp-down), each:
               int32 dout, din
               2 paths: int32 r, nw_r | uint32 Vp[r*din/32] | uint32 UpT[nw_r*dout] | float h[dout], g[din], l[r]
               float bias[dout]
  float  lnf_w[D], lnf_b[D]
  uint16 head_fp16[VOCAB*D]
  vocab: VOCAB x (int32 len, bytes)        raw bytes of each token for decoding
  prompt: int32 n, int32 ids[n]            default prompt, tokenized
"""
import os, sys, struct
import numpy as np
import torch
from transformers import AutoConfig, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "EleutherAI/pythia-14m"
BPWS = [float(b) for b in sys.argv[1:]] or [2.0, 1.0, 0.7]
PROMPT = "The history of the city began in the"

cfg = AutoConfig.from_pretrained(MODEL)
tok = AutoTokenizer.from_pretrained(MODEL)
rp = getattr(cfg, "rope_parameters", None) or {}
D, NH, NL = cfg.hidden_size, cfg.num_attention_heads, cfg.num_hidden_layers
ROT = int((D // NH) * (rp.get("partial_rotary_factor") or 0.25))
BASE = float(rp.get("rope_theta") or 10000)

def bytes_to_unicode():             # GPT-2 / GPT-NeoX byte-level BPE alphabet
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}
BYTE = bytes_to_unicode()

def token_bytes(i):
    t = tok.convert_ids_to_tokens(i)
    if t is None: return b""
    try: return bytes(BYTE[c] for c in t)
    except KeyError: return t.encode("utf-8")      # special tokens like <|endoftext|>

def pack_rows(M):
    bits = (M >= 0).astype(np.uint64).reshape(M.shape[0], -1, 32)
    return (bits << np.arange(32, dtype=np.uint64)).sum(-1).astype(np.uint32)

def f32(t): return np.ascontiguousarray(t.numpy(), dtype=np.float32).tobytes()

for bpw in BPWS:
    sd = torch.load(os.path.join(HERE, f"pythia14m_littlebit_{bpw}bpw.pt"), map_location="cpu")
    V = sd["embed_out.weight"].shape[0]
    out = [b"LBIT", struct.pack("<6i2f", 1, D, NH, NL, ROT, V, cfg.layer_norm_eps, BASE), f32(sd["gpt_neox.embed_in.weight"])]
    for i in range(NL):
        pre = f"gpt_neox.layers.{i}"
        for n in ("input_layernorm", "post_attention_layernorm"):
            out += [f32(sd[f"{pre}.{n}.weight"]), f32(sd[f"{pre}.{n}.bias"])]
        for sub in ("attention.query_key_value", "attention.dense", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h"):
            p = f"{pre}.{sub}"
            dout, r = sd[f"{p}.paths.0.U"].shape; din = sd[f"{p}.paths.0.V"].shape[0]
            out.append(struct.pack("<2i", dout, din))
            for k in range(2):
                U = sd[f"{p}.paths.{k}.U"].numpy(); Vm = sd[f"{p}.paths.{k}.V"].numpy()
                nw_r = (r + 31) // 32
                Upad = np.concatenate([U, np.ones((dout, nw_r * 32 - r), np.float32)], 1)
                out += [struct.pack("<2i", r, nw_r), pack_rows(Vm.T.copy()).tobytes(),
                        np.ascontiguousarray(pack_rows(Upad).T).tobytes(),
                        f32(sd[f"{p}.paths.{k}.h"]), f32(sd[f"{p}.paths.{k}.g"]), f32(sd[f"{p}.paths.{k}.l"])]
            out.append(f32(sd[f"{p}.bias"]))
    out += [f32(sd["gpt_neox.final_layer_norm.weight"]), f32(sd["gpt_neox.final_layer_norm.bias"]),
            sd["embed_out.weight"].numpy().astype(np.float16).tobytes()]
    for i in range(V):
        b = token_bytes(i); out += [struct.pack("<i", len(b)), b]
    ids = tok(PROMPT).input_ids
    out += [struct.pack("<i", len(ids)), np.array(ids, np.int32).tobytes()]
    fn = os.path.join(HERE, f"pythia14m_{bpw}.lbit")
    with open(fn, "wb") as f: f.write(b"".join(out))
    print(f"wrote {os.path.basename(fn)}  ({os.path.getsize(fn) / 2**20:.1f} MB)")

from huggingface_hub import hf_hub_download
import pandas as pd
text = "\n\n".join(pd.read_parquet(hf_hub_download("Salesforce/wikitext",
        "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset"))["text"])
ids = tok(text).input_ids[: 6 * 512]
with open(os.path.join(HERE, "eval_tokens.bin"), "wb") as f:
    f.write(struct.pack("<2i", 6, 512) + np.array(ids, np.int32).tobytes())
print("wrote eval_tokens.bin (6 x 512 WikiText-2 test tokens)")
