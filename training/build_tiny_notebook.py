"""
Builds kaggle/tiny_tinystories.ipynb: trains the ESP32-C6 tiny byte model on the FULL TinyStories set
on a GPU (the download happens on Kaggle's side), then LittleBit QAT. Embeds lb_core.py and
tiny/train_tiny.py exactly as they are in this repo.

usage: python kaggle/build_tiny_notebook.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "source": s.strip("\n").splitlines(True)})

md("""
# Purana · tiny TinyStories model for the ESP32-C6 (GPU training)

Same model and code as `tiny/train_tiny.py` in the repo (byte-level OPT, 4 layers, d=192, 128-byte context,
small enough for an ESP32-C6), but trained on the **full TinyStories set** with many more steps:

1. full-precision training
2. LittleBit conversion (Dual-SVID, residual, SmoothSign) + distillation from step 1

Settings: **Accelerator = GPU T4** (one is enough), **Internet = On**. About 30-45 min.
Download **`lb_2.0.pt`** (~12 MB) from the Output panel and put it in `D:\\Purana.cpp\\experiments\\esp32\\`.
""")
for src, dst in [("tools/lb_core.py", "lb_core.py"), ("experiments/esp32/train_tiny.py", "train_tiny.py")]:
    code(f"%%writefile {dst}\n" + open(os.path.join(ROOT, src), encoding="utf-8").read())
code("""
!wget -q -nc https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
!wget -q -nc https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
!ls -la *.txt
import torch; print(torch.__version__, torch.cuda.get_device_name(0))
""")
code("""
DATA, VAL = "TinyStoriesV2-GPT4-train.txt", "TinyStoriesV2-GPT4-valid.txt"
MAX_CHARS = 600_000_000      # ~600 MB of stories (the whole file is ~2.2 GB)
BATCH = 64
STEPS_FP, STEPS_QAT = 30000, 20000
BPW = 2.0
""")
md("## 1 · Full-precision model")
code("!python train_tiny.py --phase fp --steps {STEPS_FP} --batch {BATCH} --data {DATA} --val {VAL} --max-chars {MAX_CHARS} --out-dir .")
md("## 2 · LittleBit QAT (distillation from step 1)")
code("!python train_tiny.py --phase qat --steps {STEPS_QAT} --batch {BATCH} --bpw {BPW} --data {DATA} --val {VAL} --max-chars {MAX_CHARS} --out-dir .")
md("""
## Optional · also a 1.0 bits/weight version (another ~20 min), to compare quality vs. size
""")
code("# !python train_tiny.py --phase qat --steps {STEPS_QAT} --batch {BATCH} --bpw 1.0 --data {DATA} --val {VAL} --max-chars {MAX_CHARS} --out-dir .")
code("!ls -la *.pt")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(HERE, "tiny_tinystories.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", out)
