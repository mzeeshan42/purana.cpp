"""
eval_t4.py - WikiText-2 perplexity exactly as the official eval.py computes it, runnable on a T4.

Uses the official repo's get_eval_loaders / load_tokenizer / load_quantized_model. Differences from eval.py:
  * fp32 instead of bf16 (T4), and every parameter cast to fp32 after loading - the official loader
    leaves bf16 layer norms in packed checkpoints, which crashes in fp32
  * no lm-eval import (perplexity only)
  * --dump_tokens saves the exact token ids so other implementations (purana_ref, C++) use identical input

python eval_t4.py --repo LittleBit --model_id facebook/opt-125m --fp_eval True --dump_tokens eval_ids.npy
python eval_t4.py --repo LittleBit --model_id outputs/run
"""
import argparse, json, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="LittleBit")
ap.add_argument("--model_id", required=True)
ap.add_argument("--fp_eval", default="False")
ap.add_argument("--seqlen", type=int, default=2048)
ap.add_argument("--dump_tokens", default=None)
ap.add_argument("--out_json", default=None)
args = ap.parse_args()
sys.path.insert(0, os.path.abspath(args.repo))

import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import AutoModelForCausalLM
import utils.datautils as datautils
from utils.datautils import get_eval_loaders, load_tokenizer
from quantization.utils.quant_util import load_quantized_model

_orig_load = datautils.load_dataset
def _load_dataset(name, *a, **k):
    try:
        return _orig_load(name, *a, **k)
    except Exception:
        if name == "wikitext":
            return _orig_load("Salesforce/wikitext", *a, **k)
        raise
datautils.load_dataset = _load_dataset

dev = torch.device("cuda")
if args.fp_eval.lower() in ("1", "true", "yes"):
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.float32)
else:
    lbcfg = json.load(open(os.path.join(args.model_id, "littlebit_config.json")))
    # The official loader builds the skeleton inside `with torch.device("meta")`. If modeling_opt is first
    # imported there, torchao (preinstalled on Kaggle) creates tensors at import time and crashes on meta.
    # Import the model class once here, outside the meta context.
    from transformers import AutoConfig
    AutoModelForCausalLM._model_mapping[type(AutoConfig.from_pretrained(args.model_id))]
    model = load_quantized_model(args.model_id, argparse.Namespace(**lbcfg, model_id=args.model_id),
                                 torch.float32, device="cpu")
for p in model.parameters():
    if p.dtype != torch.float32:
        p.data = p.data.float()
model.to(dev).eval()

tokenizer = load_tokenizer(args.model_id)
testenc = get_eval_loaders("wikitext2", tokenizer).input_ids
if args.dump_tokens:
    np.save(args.dump_tokens, testenc[0].numpy().astype(np.int32))

# ---- identical to evaluate_model() in the official eval.py
seqlen = args.seqlen
nsamples = testenc.numel() // seqlen
nlls = []
with torch.no_grad():
    for i in tqdm(range(nsamples)):
        batch = testenc[:, (i * seqlen):((i + 1) * seqlen)].to(dev)
        logits = model(batch, use_cache=False).logits
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch[:, 1:].contiguous()
        loss = nn.CrossEntropyLoss()(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        nlls.append(loss.float() * (seqlen - 1))
ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * (seqlen - 1))).item()
print(f"[official eval, T4] {args.model_id}: wikitext2 PPL = {ppl:.4f} ({nsamples} windows of {seqlen})")
if args.out_json:
    json.dump({"model": args.model_id, "wikitext2_ppl": ppl, "windows": nsamples}, open(args.out_json, "w"))
