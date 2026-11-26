"""
Builds the Kaggle notebooks with all tools embedded (%%writefile cells), so each notebook always
contains exactly the code tested in this repo.

  littlebit_opt125m_smoke.ipynb : 1 epoch WikiText-2 on one T4 (~15 min)  -> checks the pipeline
  littlebit_opt125m_run2.ipynb  : C4+WikiText-2 on both T4s (torchrun), token budget (~3 h)

usage: python kaggle/build_notebook.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EMBED = [("tools/prna.py", "prna.py"), ("tools/add_merges.py", "add_merges.py"),
         ("tools/export_official.py", "export_official.py"),
         ("tools/purana_ref.py", "purana_ref.py"), ("training/littlebit_t4_train.py", "littlebit_t4_train.py"),
         ("training/eval_t4.py", "eval_t4.py")]

# The "Could not find cuda drivers ... GPU will not be used" line comes from TensorFlow, which Kaggle
# preinstalls and transformers imports if it finds it. PyTorch is unaffected. USE_TF=0 stops the import.
ENV = """
%env USE_TF=0
%env TF_CPP_MIN_LOG_LEVEL=3
%env TOKENIZERS_PARALLELISM=false
%env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"""


def build(fname, title, intro, config, train_md, train_cmd):
    cells = []
    md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
    code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                                   "source": s.strip("\n").splitlines(True)})
    md(f"# {title}\n\n{intro.strip()}")
    code(ENV)
    code("""
!git clone --depth 1 https://github.com/SamsungLabs/LittleBit.git
# README: transformers 4.51.x reproduces the paper; datasets<4 keeps the official loaders working
!pip install -q "transformers==4.51.3" "datasets>=2.19,<4"
""")
    code("""
import torch, transformers, datasets, sys
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__,
      "| datasets", datasets.__version__)
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i); print(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.1f} GB")
""")
    for src, dst in EMBED:
        code(f"%%writefile {dst}\n" + open(os.path.join(ROOT, src), encoding="utf-8").read())
    code(config)
    md("## 1 · FP baseline (also saves the exact evaluation token ids)")
    code("!python eval_t4.py --model_id {MODEL} --fp_eval True --dump_tokens eval_ids.npy --out_json fp.json")
    md(train_md)
    code(train_cmd)
    md("## 3 · Official evaluation of the trained checkpoint")
    code("!python eval_t4.py --model_id {RUN} --out_json lb.json")
    md("## 4 · Export to `.prna` and evaluate with Purana's reference (independent code)")
    code("""
!python export_official.py {RUN} {PRNA} --tokenizer {MODEL}
!python purana_ref.py {PRNA} --tokens eval_ids.npy --seqlen 2048 --out-json purana.json
""")
    code("""
import json, os
fp, lb, pr = (json.load(open(f)) for f in ("fp.json", "lb.json", "purana.json"))
info = json.load(open(f"{RUN}/train_info.json"))
d = abs(lb["wikitext2_ppl"] - pr["wikitext2_ppl"]) / lb["wikitext2_ppl"]
print(f"FP32 baseline               : {fp['wikitext2_ppl']:.3f}")
print(f"LittleBit {BPW} BPW (official) : {lb['wikitext2_ppl']:.3f}")
print(f"LittleBit {BPW} BPW (Purana)   : {pr['wikitext2_ppl']:.3f}")
print(f"official vs Purana          : {d:.2e} relative difference ->", "MATCH" if d < 1e-3 else "MISMATCH")
print(f"training: {info['tokens']:,} tokens, {info['steps']} steps on {info['gpus']} GPU(s), {info['train_seconds']} s, "
      f"{info['tokens_per_s']} tok/s, peak {info['peak_gpu_gb']} GB/GPU, final loss {info['final_loss']}")
print(f"{PRNA}: {os.path.getsize(PRNA) / 2**20:.1f} MB")
""")
    md("""
## Download
From the **Output** panel download `fp.json`, `lb.json`, `purana.json`, `outputs/*/train_info.json`
and optionally the `.prna` file (~90 MB, mostly the FP16 embeddings) to run it locally in Purana.
""")
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    out = os.path.join(HERE, fname)
    json.dump(nb, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", out)


build("littlebit_opt125m_smoke.ipynb",
      "Purana.cpp · LittleBit smoke test on Kaggle T4 (OPT-125m)",
      """
Runs **Samsung's official LittleBit code** on a T4 and checks that **Purana** reproduces its result.

1. FP baseline perplexity (official eval protocol, WikiText-2, 2048-token windows)
2. Official LittleBit QAT (Dual-SVID + residual + SmoothSign + KD loss), 1 epoch of WikiText-2
3. Official evaluation of the trained checkpoint
4. Export to Purana's `.prna` format and evaluate with Purana's independent reference → **must match step 3**

Settings: **Accelerator = GPU T4 x2**, **Internet = On**. Total time ≈ 15–30 min.
""",
      """
MODEL = "facebook/opt-125m"
BPW = 1.0
RUN = f"outputs/opt125m_{BPW}"
PRNA = f"opt125m_{BPW}.prna"
""",
      """
## 2 · Official LittleBit QAT on one T4
Pinned to GPU 0: with plain `python` on 2 GPUs, HF Trainer falls back to `DataParallel`, which gathers
everything on GPU 0 (where the teacher also lives) and runs out of memory.
""",
      """
!CUDA_VISIBLE_DEVICES=0 python littlebit_t4_train.py --model_id {MODEL} --dataset wikitext2 --num_train_epochs 1 \\
    --per_device_train_batch_size 4 --lr 1e-4 --warmup_ratio 0.02 --eff_bit {BPW} \\
    --residual True --quant_func SmoothSign --l2l_loss_scale 10 --save_dir {RUN}
""")

build("littlebit_opt125m_run2.ipynb",
      "Purana.cpp · LittleBit run 2 on 2× T4 (OPT-125m, C4 + WikiText-2)",
      """
Same pipeline as the smoke test (which gave WikiText-2 PPL **281.17** after 2.4M tokens, matched exactly by Purana),
but with much more training:

* **both T4s** with `torchrun` (DistributedDataParallel: one process, one student and one teacher per GPU)
* the paper's **`c4_wiki`** training set (C4 shard 0 + WikiText-2 train, ~170M tokens)
* a fixed **token budget** (`STEPS` below), cosine schedule over that budget

Settings: **Accelerator = GPU T4 x2**, **Internet = On**.
Use **Save Version → Save & Run All (Commit)** so it keeps running with the browser closed (≈ 3 h total).
""",
      """
MODEL = "facebook/opt-125m"
BPW = 1.0
GPUS = 2
PER_GPU_BATCH = 4                      # global batch = 8 x 2048 = 16,384 tokens per step
STEPS = 4000                           # 4000 x 16,384 = 65.5M tokens (~27x the smoke test), ~2-2.5 h
RUN = f"outputs/opt125m_{BPW}_c4wiki"
PRNA = f"opt125m_{BPW}_c4wiki.prna"
""",
      """
## 2 · Official LittleBit QAT on both T4s
First tokenize the data once with a single process (~15 min for the C4 shard), then train with `torchrun`.
""",
      """
!python littlebit_t4_train.py --model_id {MODEL} --dataset c4_wiki --prepare_only True
!torchrun --nproc_per_node {GPUS} littlebit_t4_train.py --model_id {MODEL} --dataset c4_wiki --max_steps {STEPS} \\
    --per_device_train_batch_size {PER_GPU_BATCH} --lr 1e-4 --warmup_ratio 0.02 --eff_bit {BPW} \\
    --residual True --quant_func SmoothSign --l2l_loss_scale 10 --save_dir {RUN}
""")

