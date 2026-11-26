"""
Builds kaggle/push/gemma-lb-tpu/: notebook + metadata for the LittleBit-2 run of Gemma 4 E2B-it at 0.3 bits per
weight on a Kaggle TPU v5e-8. Embeds kaggle/gemma_lb_tpu.py.
usage: python kaggle/build_gemma_tpu_notebook.py [slug] [previous-session-slug]
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SLUG = sys.argv[1] if len(sys.argv) > 1 else "gemma-lb-tpu"
PREV = sys.argv[2] if len(sys.argv) > 2 else None
LB_COMMIT = "0ceadcf"          # SamsungLabs/LittleBit, 2026-11-22: LittleBit-2 ITQ init + fp16-safe forward
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "source": s.strip("\n").splitlines(True)})

md("""
# Gemma 4 E2B-it -> LittleBit-2 at 0.3 bits per weight on TPU v5e-8 (resumable)

One process drives all 8 TPU chips (XLA SPMD): weights sharded over the chips, each batch split over them, bf16.
Data: 80% UltraChat conversations + 20% C4 web text. Teacher PPL is checked against the T4 runs first.
Saves the full state to `outputs/ckpt/last.pt` every 45 min and the small inference checkpoint to
`outputs/gemma4_e2b_lb0.3/`. Stops by itself after 8.3 h (TPU sessions end at 9 h).

Next session: attach this notebook's output as input; the script finds `ckpt/last.pt` and continues.
""")
code("""
%env PJRT_DEVICE=TPU
%env USE_TF=0
%env TF_CPP_MIN_LOG_LEVEL=3
%env TOKENIZERS_PARALLELISM=false
""")
code(f"""
!git clone -q https://github.com/SamsungLabs/LittleBit.git && cd LittleBit && git checkout -q {LB_COMMIT} && git log -1 --format="LittleBit %h %ci %s"
!pip install -q "transformers==5.24.1"
!python -c "import torch, torch_xla, transformers, datasets; print('torch', torch.__version__, '| torch_xla', torch_xla.__version__, '| transformers', transformers.__version__, '| datasets', datasets.__version__)"
!free -g | head -2; nproc
!ls /kaggle/input 2>/dev/null; find /kaggle/input -name last.pt 2>/dev/null
""")
code("%%writefile gemma_lb_tpu.py\n" + open(os.path.join(HERE, "gemma_lb_tpu.py"), encoding="utf-8").read())
md("## Train (output streams below, also in `outputs/log.txt`)")
code("""
!python gemma_lb_tpu.py --bits 0.3 --batch 32 --accum 1 --total_tokens 300e6 --chat_frac 0.8 \\
    --eval_every 250 --log_every 10 --ckpt_minutes 45 --hours 8.3 --resume auto --out outputs; echo "exit code $?"
""")
md("## Small download (log, results, inference checkpoint)")
code("""
!cd outputs && zip -qr ../gemma_lb_small.zip log.txt results.json gemma4_e2b_lb0.3 ckpt/meta.json 2>/dev/null; cd .. && ls -la gemma_lb_small.zip
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
d = os.path.join(HERE, "push", SLUG)
os.makedirs(d, exist_ok=True)
json.dump(nb, open(os.path.join(d, "gemma_lb_tpu.ipynb"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
json.dump({"id": f"zeeshan6009/{SLUG}", "title": SLUG, "code_file": "gemma_lb_tpu.ipynb", "language": "python",
           "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": True, "enable_internet": True,
           "dataset_sources": [], "kernel_sources": [f"zeeshan6009/{PREV}"] if PREV else [], "competition_sources": []},
          open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
print("wrote", d)
