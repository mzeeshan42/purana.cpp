"""
Builds kaggle/gemma_lb_train.ipynb: the long, resumable LittleBit-2 run of Gemma 4 E2B-it at 0.1 bits per weight
on both T4s (data parallel). Embeds kaggle/gemma_lb_train.py.
usage: python kaggle/build_gemma_train_notebook.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
LB_COMMIT = "0ceadcf"          # SamsungLabs/LittleBit, 2026-11-22: LittleBit-2 ITQ init + fp16-safe forward
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "source": s.strip("\n").splitlines(True)})

md("""
# Gemma 4 E2B-it -> LittleBit-2, 0.1 bits per weight: training run v4 (resumable)

**What it does**
1. **Teacher check** (~5 min): our Gemma 4 loader vs the stock Hugging Face model on the same text. Stops if they differ.
2. **Training** on **both T4s** (each GPU: teacher + student, half of every batch, gradients averaged).
   Data: **50% C4 web text + 50% UltraChat conversations** in the Gemma chat template, streamed.
   Eval (WikiText-2 and held-out chat perplexity + a chat sample) every 250 steps (~1 h).
3. Saves the full training state every 30 min to `outputs/ckpt/last.pt` (~1.6 GB) and the small inference
   checkpoint to `outputs/gemma4_e2b_lb0.1/` (~26 MB). Stops by itself after 11 h.

**How to run**
- Settings: **Accelerator = GPU T4 x2**, **Internet = on**.
- Use **Save Version -> Save & Run All (Commit)** so it runs in the background for up to 12 h (the browser can be closed).

**Next session (continue training)**
- Open the notebook -> **Add Input** -> *Your Work* -> *Notebooks* -> pick **this notebook** (the finished version's output).
- Set `RUN_CHECK = False` below and **Save & Run All** again. The script finds `ckpt/last.pt` under `/kaggle/input`
  and continues: same learning-rate schedule (150M tokens in total, ~4 sessions), data continues where it stopped.
""")
code("""
%env USE_TF=0
%env TF_CPP_MIN_LOG_LEVEL=3
%env TOKENIZERS_PARALLELISM=false
%env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
""")
code("""
RUN_CHECK = True        # teacher check; set False when continuing from a previous session
TOTAL_TOKENS = "150e6"  # whole schedule across all sessions - keep the same value in every session
""")
code(f"""
!git clone -q https://github.com/SamsungLabs/LittleBit.git && cd LittleBit && git checkout -q {LB_COMMIT} && git log -1 --format="LittleBit %h %ci %s"
!pip install -q "transformers==5.24.1"
!python -c "import torch, transformers, datasets; print('torch', torch.__version__, '| transformers', transformers.__version__, '| datasets', datasets.__version__); [print(f'GPU {{i}}:', torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]"
!free -g | head -2
!ls /kaggle/input 2>/dev/null; find /kaggle/input -name last.pt 2>/dev/null
""")
code("%%writefile gemma_lb_train.py\n" + open(os.path.join(HERE, "gemma_lb_train.py"), encoding="utf-8").read())
md("## 1. Teacher check")
code("""
import json
if RUN_CHECK:
    !python gemma_lb_train.py --mode check --out outputs
    r = json.load(open("outputs/teacher_check.json"))
    assert r["ok"], f"teacher check failed: {r} - stop here and send me the log"
""")
md("## 2. Train (both GPUs; output streams below, also in `outputs/log.txt`)")
code("""
!torchrun --standalone --nproc_per_node 2 gemma_lb_train.py --mode train --bits 0.1 --batch 4 --accum 2 \\
    --total_tokens {TOTAL_TOKENS} --chat_frac 0.5 --eval_every 250 --log_every 25 --ckpt_minutes 30 --hours 11.0 \\
    --resume auto --out outputs
""")
md("## 3. Small download\nLog, results and the 26 MB inference checkpoint (the 1.6 GB `ckpt/` stays in the notebook output for resuming).")
code("""
!cd outputs && zip -qr ../gemma_lb_small.zip log.txt results.json teacher_check.json gemma4_e2b_lb0.1 2>/dev/null; cd .. && ls -la gemma_lb_small.zip
from IPython.display import FileLink; FileLink("gemma_lb_small.zip")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(HERE, "gemma_lb_train.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", out)
