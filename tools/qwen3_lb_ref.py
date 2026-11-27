"""
qwen3_lb_ref.py - CPU reference runner for LittleBit Qwen3 checkpoints in the official packed format
(e.g. DaddyDevam/littlebit-qwen3-0.6b, LittleBitLLM/littlebit-qwen3-8b-0.55bpw).

Each LittleBit layer is rebuilt as its effective dense weight
    W = diag(u1) . sign(U) . diag(v1 * u2) . sign(V) . diag(v2)   (+ the same for the residual path *_R)
which gives exactly the official forward  y = ((((x * v2) @ sign(V)^T) * (v1*u2)) @ sign(U)^T) * u1,
then the stock Hugging Face Qwen3 model runs it. Signs are unpacked with the official convention
(int32 words, least-significant bit first, bit 1 = -1).

usage:
  python tools/qwen3_lb_ref.py CKPT_DIR --ppl-wiki 8 [--ctx 2048]     WikiText-2 test perplexity (first N windows)
  python tools/qwen3_lb_ref.py CKPT_DIR --prompt "text" [--n 64] [--chat]
"""
import argparse, json, math, os, time
import torch
from safetensors.torch import load_file

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--ppl-wiki", type=int, default=0)
ap.add_argument("--ctx", type=int, default=2048)
ap.add_argument("--prompt")
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template (thinking off)")
ap.add_argument("--threads", type=int, default=6)
ap.add_argument("--dump", nargs=2, metavar=("TEXT_FILE", "PREFIX"),
                help="tokenize TEXT_FILE (first --ctx tokens) -> PREFIX_ids.npy (int32) and PREFIX_logits.npy (float32)")
args = ap.parse_args()
torch.set_num_threads(args.threads)

from transformers import AutoConfig, AutoTokenizer, Qwen3ForCausalLM


def unpack(packed, shape):
    """official binary_unpacker: (rows, words) int32 -> (rows, cols) {-1, +1}"""
    rows, cols = shape
    shifts = torch.arange(32, dtype=torch.int32)
    bits = ((packed.unsqueeze(-1) >> shifts) & 1).reshape(rows, -1)[:, :cols]
    return (1 - 2 * bits).float()


t0 = time.time()
sd = load_file(os.path.join(args.ckpt, "model.safetensors"))
cfg = AutoConfig.from_pretrained(args.ckpt)
dense, n_lb, n_bits, n_w = {}, 0, 0, 0
for k in list(sd):
    if not k.endswith(".U_packed"):
        continue
    pre = k[: -len(".U_packed")]
    W = 0
    for s in ("", "_R"):
        if pre + ".U" + s + "_packed" not in sd:
            continue
        U = unpack(sd[pre + ".U" + s + "_packed"], sd[pre + ".U" + s + "_shape"].tolist())
        V = unpack(sd[pre + ".V" + s + "_packed"], sd[pre + ".V" + s + "_shape"].tolist())
        f = lambda n: sd[pre + "." + n + s].float().reshape(-1)
        W = W + (f("u1")[:, None] * U) @ ((f("v1") * f("u2"))[:, None] * V) * f("v2")[None, :]
        n_bits += U.numel() + V.numel()
    dense[pre + ".weight"] = W
    n_lb += 1; n_w += W.numel()
for k, v in sd.items():
    if not any(s in k for s in ("_packed", "_shape", ".u1", ".u2", ".v1", ".v2")):
        dense[k] = v.float()
print(f"{n_lb} LittleBit layers, {n_w / 1e6:.0f}M weights, {n_bits / n_w:.3f} sign bits per weight "
      f"(+ scales) | rebuilt in {time.time() - t0:.0f}s")

model = Qwen3ForCausalLM(cfg).eval()
missing, unexpected = model.load_state_dict(dense, strict=False)
missing = [k for k in missing if k != "lm_head.weight"]                     # tied to the embedding
assert not missing and not unexpected, (missing[:5], unexpected[:5])
model.tie_weights()
tok = AutoTokenizer.from_pretrained(args.ckpt)

if args.dump:
    import numpy as np
    ids = tok(open(args.dump[0], encoding="utf-8").read(), return_tensors="pt").input_ids[0][: args.ctx]
    with torch.no_grad():
        lg = model(ids[None]).logits[0].float().numpy()
    np.save(args.dump[1] + "_ids.npy", ids.numpy().astype(np.int32)); np.save(args.dump[1] + "_logits.npy", lg)
    print(f"dumped {ids.numel()} ids and logits -> {args.dump[1]}_*.npy")

if args.ppl_wiki:
    from huggingface_hub import hf_hub_download                              # same text as datasets' wikitext-2-raw-v1 test
    import pyarrow.parquet as pq
    f = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    text = "\n\n".join(pq.read_table(f).column("text").to_pylist())
    ids = tok(text, return_tensors="pt").input_ids[0]
    nll, n, t0 = 0.0, 0, time.time()
    with torch.no_grad():
        for w in range(min(args.ppl_wiki, ids.numel() // args.ctx)):
            x = ids[w * args.ctx:(w + 1) * args.ctx][None]
            lg = model(x).logits[0, :-1].float()
            nll += torch.nn.functional.cross_entropy(lg, x[0, 1:], reduction="sum").item(); n += x.numel() - 1
            print(f"  window {w + 1}: running PPL {math.exp(nll / n):.3f}", flush=True)
    print(f"WikiText-2 test PPL {math.exp(nll / n):.3f} over {n} tokens (ctx {args.ctx}, {time.time() - t0:.0f}s)")

if args.prompt:
    if args.chat:
        p = tok.apply_chat_template([{"role": "user", "content": args.prompt}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
    else:
        p = args.prompt
    x = tok(p, return_tensors="pt").input_ids
    with torch.no_grad():
        out = model.generate(x, max_new_tokens=args.n, do_sample=False, repetition_penalty=1.1)
    print("---\n" + tok.decode(out[0, x.shape[1]:], skip_special_tokens=True))
