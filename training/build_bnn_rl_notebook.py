"""
Builds kaggle/bnn_rl_discovery.ipynb: an RL agent that must discover how to train a tiny binary network (GPU 0)
and a tiny ternary network (GPU 1) at the same time, from raw facts only. Embeds experiments/bnn_rl/bnn_rl.py.
usage: python kaggle/build_bnn_rl_notebook.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                               "source": s.strip("\n").splitlines(True)})

md("""
# Can an RL agent discover how to train a binary network?

A tiny network (4 -> 4 -> 2, 30 weights) must learn a random truth table. The **agent** sees only raw facts -
every weight, its own free memory bits, every neuron's output on all 16 inputs, and the targets - and each step
changes one weight and/or writes its memory. No error signal, no gradients, no hints. Every episode is a new task,
so it has to learn a *method*, not answers.

* **GPU 0: binary** weights {-1, +1}  -  **GPU 1: ternary** weights {-1, 0, +1}
* Learner: PPO. Yardsticks: random changes, and an oracle hill-climber that tries every change (cheats).
* Every few evaluations it also prints **behaviour**: do its changes actually help? does it undo its own moves
  (search) or move steadily (a rule)? which layer does it work on? how does it use its memory?

Settings: **Accelerator = GPU T4 x2**. Internet not needed. ~1-2 h for 2000 iterations.
""")
code("%%writefile bnn_rl.py\n" + open(os.path.join(ROOT, "experiments", "bnn_rl", "bnn_rl.py"), encoding="utf-8").read())
code("""
ITERS = 2000
import subprocess, time, torch
print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
procs = {k: subprocess.Popen(["python", "bnn_rl.py", "--kind", k, "--gpu", str(g), "--iters", str(ITERS)],
                             stdout=open(f"{k}.log", "w"), stderr=subprocess.STDOUT)
         for k, g in (("binary", 0), ("ternary", 1))}
while any(p.poll() is None for p in procs.values()):
    time.sleep(120)
    for k in procs:
        lines = open(f"{k}.log").read().strip().splitlines()
        print(f"[{k}] " + (lines[-1] if lines else "starting..."))
print({k: p.returncode for k, p in procs.items()})
""")
md("## Full logs (baselines, learning curve, behaviour)")
code("""
for k in ("binary", "ternary"):
    print("=" * 30, k, "=" * 30)
    print(open(f"{k}.log").read())
""")
md("""
## Download
`out_binary/` and `out_ternary/` contain `results.json` (all numbers), `log.txt` and the trained agent `agent.pt`.
""")
code("!ls -la out_binary out_ternary")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(HERE, "bnn_rl_discovery.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", out)
