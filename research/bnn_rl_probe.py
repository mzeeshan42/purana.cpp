"""
bnn_rl_probe.py - what did the Kaggle RL agent learn? (runs on CPU)
  1. fair yardsticks: cheaters that try every change AND make random sideways moves (stochastic hill-climbing)
  2. ablation: hide one group of its inputs and measure how much worse it gets -> what it actually uses
  3. credit assignment: does it prefer the changes that really help (oracle), and does its preference track a
     "backprop sign" score computed afterwards (straight-through chain rule)? The agent never saw either.
usage: python research/bnn_rl_probe.py binary|ternary [run_dir]
"""
import os, sys
kind = sys.argv[1]
run = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_run")
tmp = os.path.join(os.environ.get("TEMP", "."), "bnn_rl_probe_tmp")
sys.argv = ["bnn_rl.py", "--kind", kind, "--out", tmp]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from torch.distributions import Categorical
import bnn_rl as B                                       # same environment code as the Kaggle run (verified identical)

torch.manual_seed(0)
agent = B.Agent()
agent.load_state_dict(torch.load(os.path.join(run, f"out_{kind}", "agent.pt"), map_location="cpu"))
agent.eval()
NT = 1024
Y = B.new_tasks(NT, torch.Generator().manual_seed(4321))
out = []
p = lambda s: (print(s, flush=True), out.append(s))


def oracle_all(env):
    C, ids = B.all_changes(env.W)
    ca = B.acc_of(C.flatten(0, 1), env.Y.repeat_interleave(C.shape[1], 0)).view(env.B, -1)
    return ca, ids


def stochastic_cheater(mode):
    """sideways: best improving change, else a random NEUTRAL change, else random.
       uphill_or_flat: a uniformly random change among all that do not lower accuracy."""
    def pol(env):
        ca, ids = oracle_all(env)
        cur = env.acc[:, None]
        r = torch.rand_like(ca)
        if mode == "sideways":
            imp = ca > cur
            score = torch.where(imp, 2 + ca + 1e-3 * r, torch.where(ca == cur, r, -1 + r))
        else:
            score = torch.where(ca >= cur, 1 + r, r - 1)
        pick = score.argmax(1)
        return ids[torch.arange(env.B), pick], torch.full((env.B,), B.NA_M - 1)
    return pol


def agent_pol(mask=None):
    def pol(env):
        o = env.obs()
        if mask is not None:
            o = o.clone(); o[:, mask] = o[:, mask][torch.randperm(o.shape[0])]    # shuffle that group across tasks
        lw, lm, _ = agent(o)
        return Categorical(logits=lw).sample(), Categorical(logits=lm).sample()
    return pol


def ev(pol, n=NT):
    r = B.evaluate(pol, Y[:n])
    return f"solved {r['solved'] * 100:5.1f}% | final acc {r['final_acc'] * 100:5.1f}% | steps {r['steps_to_solve'] or 0:5.1f}"


with torch.no_grad():
    p(f"===== {kind}: {NT} unseen tasks, {B.a.T} steps max =====")
    p("\n--- 1. yardsticks (the cheaters try every possible change before each move; the agent tries none) ---")
    p(f"random changes                         : {ev(B.random_policy)}")
    p(f"cheater, greedy (best change)          : {ev(B.oracle_policy)}")
    p(f"cheater, greedy + random sideways moves: {ev(stochastic_cheater('sideways'))}")
    p(f"cheater, random non-worsening change   : {ev(stochastic_cheater('uphill'))}")
    p(f"RL agent (sampled, no lookahead)       : {ev(agent_pol())}")

    p("\n--- 2. what does it use? (shuffle one group of its inputs across tasks) ---")
    i = 0; groups = {}
    for name, n in [("weights", B.NW), ("memory", B.NW * B.a.mem), ("hidden outputs", 64), ("network outputs", 32), ("targets", 32)]:
        groups[name] = list(range(i, i + n)); i += n
    for name, idx in groups.items():
        p(f"without {name:16s}: {ev(agent_pol(idx))}")

    p("\n--- 3. credit assignment: where does it put its probability? ---")
    g = torch.Generator().manual_seed(7)
    env = B.Env(512, g, fixed_Y=Y[:512])
    mass = dict(helps=0.0, neutral=0.0, hurts=0.0, noop=0.0); unif = dict(helps=0.0, neutral=0.0, hurts=0.0)
    corr_oracle, corr_bp, top1_helps, n_steps = [], [], 0.0, 0
    X5 = B.X5
    for t in range(16):
        o = env.obs(); lw, lm, _ = agent(o)
        prob = lw.softmax(1)
        ca, ids = oracle_all(env)                                  # (N, K) accuracy after each change
        d = ca - env.acc[:, None]
        pc = prob[torch.arange(env.B)[:, None], ids]                # agent probability of each change
        for k, m in (("helps", d > 0), ("neutral", d == 0), ("hurts", d < 0)):
            mass[k] += (pc * m).sum(1).mean().item(); unif[k] += m.float().mean(1).mean().item()
        mass["noop"] += prob[:, -1].mean().item()
        top1_helps += (d.gather(1, pc.argmax(1, keepdim=True)) > 0).float().mean().item()
        # "backprop sign" score (straight-through chain rule), computed here only to compare:
        W = env.W; Bn = env.B
        W1, W2 = W[:, :20].view(Bn, 4, 5), W[:, 20:].view(Bn, 2, 5)
        hp = torch.einsum("si,bji->bsj", X5, W1); h = torch.where(hp >= 0, 1.0, -1.0)
        h5 = torch.cat([h, torch.ones(Bn, 16, 1)], 2)
        op = torch.einsum("bsi,bki->bsk", h5, W2); oo = torch.where(op >= 0, 1.0, -1.0)
        dout = (env.Y - oo) / 2                                     # wanted change of each output (-1, 0, +1)
        g2 = torch.einsum("bsk,bsi->bki", dout, h5)                # descent direction for output weights
        dh = torch.einsum("bsk,bkj->bsj", dout, W2[:, :, :4]) * (hp.abs() <= 1).float()
        g1 = torch.einsum("bsj,si->bji", dh, X5)
        gvec = torch.cat([g1.flatten(1), g2.flatten(1)], 1)          # (N, 30)
        Cw, _ = B.all_changes(W)
        bp = ((Cw - W[:, None]) * gvec[:, None]).sum(2)              # score of each change along the descent direction
        def rcorr(x, y):                                             # per-task Spearman, averaged
            rx, ry = x.argsort(1).argsort(1).float(), y.argsort(1).argsort(1).float()
            rx, ry = rx - rx.mean(1, keepdim=True), ry - ry.mean(1, keepdim=True)
            return ((rx * ry).sum(1) / ((rx.pow(2).sum(1) * ry.pow(2).sum(1)).sqrt() + 1e-9)).mean().item()
        corr_oracle.append(rcorr(pc, d)); corr_bp.append(rcorr(pc, bp))
        n_steps += 1
        aw, am = Categorical(logits=lw).sample(), Categorical(logits=lm).sample()
        env.step(aw, am, auto_reset=False)
    p(f"probability on changes that HELP   : agent {mass['helps'] / n_steps * 100:5.1f}%  vs uniform {unif['helps'] / n_steps * 100:5.1f}%")
    p(f"probability on NEUTRAL changes     : agent {mass['neutral'] / n_steps * 100:5.1f}%  vs uniform {unif['neutral'] / n_steps * 100:5.1f}%")
    p(f"probability on changes that HURT   : agent {mass['hurts'] / n_steps * 100:5.1f}%  vs uniform {unif['hurts'] / n_steps * 100:5.1f}%")
    p(f"probability of doing nothing       : {mass['noop'] / n_steps * 100:5.1f}%")
    p(f"its single favourite change helps  : {top1_helps / n_steps * 100:5.1f}% of the time")
    p(f"rank correlation of its preferences with the TRUE effect (oracle)      : {sum(corr_oracle) / n_steps:+.3f}")
    p(f"rank correlation of its preferences with the backprop-sign score       : {sum(corr_bp) / n_steps:+.3f}")

open(os.path.join(run, f"probe_{kind}.txt"), "w").write("\n".join(out) + "\n")
