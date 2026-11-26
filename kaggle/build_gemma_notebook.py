"""
Builds kaggle/gemma_lb_smoke.ipynb: LittleBit-2 smoke test on Gemma 4 E2B-it with both T4s
(teacher on GPU 1, student on GPU 0). Embeds kaggle/gemma_lb.py.
usage: python kaggle/build_gemma_notebook.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
LB_COMMIT = "0ceadcf"          # SamsungLabs/LittleBit, 2026-11-22: LittleBit-2 ITQ init + fp16-safe forward
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "source": s.strip("\n").splitlines(True)})

md("""
# Gemma 4 E2B-it -> LittleBit-2 (0.1 and 0.3 bits per weight): smoke test v3

Checks the whole pipeline before a long run:
1. downloads Gemma 4 E2B-it (text decoder only is used), measures the teacher's WikiText-2 perplexity in **fp32 vs fp16**
   (T4 has no bf16; Gemma can overflow in fp16) and picks the teacher precision
2. for **0.1** and **0.3 bits per weight**: LittleBit-2 init (official code, Joint-ITQ), perplexity right after init,
   **120 QAT steps** (KL + hidden-state distillation from the teacher), perplexity again, a chat sample, save
   - diagnostics before and after training: weight error per matrix type, hidden-state error per layer
   - v2: loss scaling starts at 1 (v1 skipped ~18 steps on fp16 overflow), batch 4 / 2 instead of 1 (halves automatically on out-of-memory),
     faster head loss (analytic gradient), time split teacher / student / backward
   - v3: fused LittleBit layer (same maths as the official one, verified to 1e-7: scales folded into the
     small sign matrices, both paths in one matmul pair) - the official layer made the student 2.6x slower than the teacher
3. prints memory per GPU and training speed -> how many tokens a full 11 h session would see

Settings: **Accelerator = GPU T4 x2**, **Internet = on**. Expected time ~60-80 min (mostly download + init + eval).
""")
code("""
%env USE_TF=0
%env TF_CPP_MIN_LOG_LEVEL=3
%env TOKENIZERS_PARALLELISM=false
%env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
""")
code(f"""
!git clone -q https://github.com/SamsungLabs/LittleBit.git && cd LittleBit && git checkout -q {LB_COMMIT} && git log -1 --format="LittleBit %h %ci %s"
# Gemma 4 needs a recent transformers (tested with 5.24.1)
!pip install -q "transformers==5.24.1"
!python -c "import torch, transformers, datasets; print('torch', torch.__version__, '| transformers', transformers.__version__, '| datasets', datasets.__version__); [print(f'GPU {{i}}:', torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]"
!free -g | head -2
""")
code("%%writefile gemma_lb.py\n" + open(os.path.join(HERE, "gemma_lb.py"), encoding="utf-8").read())
md("## Run (output streams below; also saved to `outputs/log.txt`)")
code("""
!python gemma_lb.py --mode smoke --bits 0.1,0.3 --batch 4,4 --steps 120 --seqlen 1024 --eval_windows 8 --out outputs
""")
md("## Download\nOne small zip with the log, `results.json` and both trained checkpoints.")
code("""
!cd outputs && zip -qr ../gemma_smoke_results.zip . && cd .. && ls -la gemma_smoke_results.zip
from IPython.display import FileLink; FileLink("gemma_smoke_results.zip")
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(HERE, "gemma_lb_smoke.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", out)
