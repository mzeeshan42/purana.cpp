"""
bnn_rl.py - let an RL agent discover HOW to train a tiny binary / ternary network, from raw facts only.

Network : 4 inputs -> 4 hidden -> 2 outputs (+ a bias input per neuron) = 30 weights.
          neuron = sign(sum w*x), sign(0) = +1.   binary w in {-1,+1}, ternary w in {-1,0,+1}
Task    : the full truth table (16 rows). Target = a random teacher network of the same kind (always solvable).
          Every episode is a new task and a new random starting network -> the agent must learn a METHOD.

What the agent sees (raw, nothing derived):
  every weight value | its own free memory bits per weight | every hidden neuron's output on all 16 rows |
  every output neuron's output on all 16 rows | the targets.
  No error signal, no margins, no gradients, no hint which weight matters.
What it does each step:
  change one weight (binary: flip one of 30, ternary: set one of 30 to -1/0/+1) or do nothing, AND
  write one weight's memory slot (2 bits each, meaning decided by the agent) or do nothing.
Reward  : change in truth-table accuracy each step, +1 when the task is solved (episode ends), max 64 steps.
Learner : PPO.

Baselines (same environment): random changes, and an "oracle hill-climber" that tries every possible change
and keeps the best one (it cheats - it is only a yardstick for how fast a task CAN be solved).
After training, the agent is inspected with things it never saw: did its flips actually help? does it
undo its own moves (search) or move steadily (a rule)? how does it use its memory?

usage: python bnn_rl.py --kind binary --gpu 0 --iters 2000
"""
import argparse, itertools, json, os, time
import torch
import torch.nn as nn
from torch.distributions import Categorical

ap = argparse.ArgumentParser()
ap.add_argument("--kind", choices=["binary", "ternary"], default="binary")
ap.add_argument("--gpu", type=int, default=0)
ap.add_argument("--iters", type=int, default=2000)
ap.add_argument("--envs", type=int, default=4096)
ap.add_argument("--rollout", type=int, default=64)
ap.add_argument("--T", type=int, default=64)          # max steps per episode
ap.add_argument("--mem", type=int, default=2)         # free memory bits per weight
ap.add_argument("--hidden", type=int, default=512)
ap.add_argument("--lr", type=float, default=2.5e-4)
ap.add_argument("--eval-every", type=int, default=50)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None)
a = ap.parse_args()
dev = torch.device(f"cuda:{a.gpu}" if torch.cuda.is_available() else "cpu")
torch.manual_seed(a.seed)
OUT = a.out or f"out_{a.kind}"
os.makedirs(OUT, exist_ok=True)

X = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=4)), device=dev)
X5 = torch.cat([X, torch.ones(16, 1, device=dev)], 1)
NW = 30
VALS = torch.tensor([-1.0, 1.0] if a.kind == "binary" else [-1.0, 0.0, 1.0], device=dev)
NV = len(VALS)
NA_W = NW + 1 if a.kind == "binary" else NW * 3 + 1          # last = do nothing
NMEM = 2 ** a.mem
NA_M = NW * NMEM + 1                                          # last = do nothing
NOBS = NW + NW * a.mem + 16 * 4 + 16 * 2 + 16 * 2


def forward(W):                                               # W (B,30) -> hidden (B,16,4), out (B,16,2)
    B = W.shape[0]
    hp = torch.einsum("si,bji->bsj", X5, W[:, :20].view(B, 4, 5))
    h = torch.where(hp >= 0, 1.0, -1.0)
    h5 = torch.cat([h, torch.ones(B, 16, 1, device=dev)], 2)
    op = torch.einsum("bsi,bki->bsk", h5, W[:, 20:].view(B, 2, 5))
    return h, torch.where(op >= 0, 1.0, -1.0)


def rand_w(n, g=None):
    return VALS[torch.randint(0, NV, (n, NW), device=dev, generator=g)]


def new_tasks(n, g=None):
    out, k = [], 0
    while k < n:
        Y = forward(rand_w(4 * n, g))[1]
        Y = Y[(Y.std(1) > 0).all(1)]                          # both outputs must vary over the 16 rows
        out.append(Y); k += len(Y)
    return torch.cat(out)[:n]


def acc_of(W, Y):
    return (forward(W)[1] == Y).float().mean((1, 2))


class Env:
    def __init__(self, B, g=None, fixed_Y=None):
        self.B, self.g = B, g
        self.W = rand_w(B, g); self.Y = fixed_Y.clone() if fixed_Y is not None else new_tasks(B, g)
        self.M = torch.zeros(B, NW, dtype=torch.long, device=dev)
        self.t = torch.zeros(B, dtype=torch.long, device=dev)
        self.acc = acc_of(self.W, self.Y)
        self.ep_solved, self.ep_len = [], []

    def reset(self, m):
        n = int(m.sum())
        if n == 0: return
        self.W[m] = rand_w(n, self.g); self.Y[m] = new_tasks(n, self.g)
        self.M[m] = 0; self.t[m] = 0; self.acc[m] = acc_of(self.W[m], self.Y[m])

    def obs(self):
        h, o = forward(self.W)
        mb = ((self.M[..., None] >> torch.arange(a.mem, device=dev)) & 1).float() * 2 - 1
        return torch.cat([self.W, mb.flatten(1), h.flatten(1), o.flatten(1), self.Y.flatten(1)], 1)

    def apply(self, aw, am):
        ar = torch.arange(self.B, device=dev)
        if a.kind == "binary":
            ch = aw < NW; i = aw.clamp(max=NW - 1)
            self.W[ar[ch], i[ch]] *= -1
        else:
            i = (aw // 3).clamp(max=NW - 1); nv = VALS[aw % 3]
            ch = (aw < NW * 3) & (self.W[ar, i] != nv)            # setting a weight to its own value is no change
            self.W[ar[ch], i[ch]] = nv[ch]
        cm = am < NW * NMEM; j = (am // NMEM).clamp(max=NW - 1)
        self.M[ar[cm], j[cm]] = (am % NMEM)[cm]
        return ch, i

    def step(self, aw, am, auto_reset=True):
        old = self.acc
        self.apply(aw, am)
        self.acc = acc_of(self.W, self.Y)
        solved = self.acc == 1
        r = (self.acc - old) + solved.float()
        self.t += 1
        done = solved | (self.t >= a.T)
        if auto_reset and done.any():
            self.ep_solved += solved[done].float().tolist(); self.ep_len += self.t[done].tolist()
            self.reset(done)
        return r, done


class Agent(nn.Module):
    def __init__(self):
        super().__init__()
        H = a.hidden
        self.body = nn.Sequential(nn.Linear(NOBS, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU())
        self.pw, self.pm, self.v = nn.Linear(H, NA_W), nn.Linear(H, NA_M), nn.Linear(H, 1)

    def forward(self, o):
        z = self.body(o)
        return self.pw(z), self.pm(z), self.v(z).squeeze(-1)


# ---------------------------------------------------------------- evaluation (fixed held-out tasks)
def all_changes(W):
    """every possible single-weight change -> (B, K, 30) candidate weights, and the action id of each"""
    B = W.shape[0]
    if a.kind == "binary":
        C = W[:, None].repeat(1, NW, 1); idx = torch.arange(NW, device=dev)
        C[:, idx, idx] *= -1
        return C, idx.expand(B, -1)
    C = W[:, None].repeat(1, NW * 3, 1); k = torch.arange(NW * 3, device=dev)
    C[:, k, k // 3] = VALS[k % 3]
    return C, k.expand(B, -1)


@torch.no_grad()
def evaluate(policy, Y, record=False):
    """policy(env) -> (aw, am). Runs a.T steps on fixed tasks; solved envs stop counting."""
    g = torch.Generator(device=dev).manual_seed(1234)
    env = Env(Y.shape[0], g, fixed_Y=Y)
    first = torch.full((env.B,), -1, dtype=torch.long, device=dev)
    st = dict(changes=0, helped=0, hurt=0, neutral=0, undo=0, hidden=0, mem_writes=0, base_helpful=0.0, n_base=0,
              change_given_mem=[0] * NMEM, seen_mem=[0] * NMEM)
    last = torch.full((env.B, NW), -100, dtype=torch.long, device=dev)
    for t in range(a.T):
        active = first < 0
        if record:
            C, _ = all_changes(env.W)
            ca = acc_of(C.flatten(0, 1), env.Y.repeat_interleave(C.shape[1], 0)).view(env.B, -1)
            st["base_helpful"] += (ca > env.acc[:, None]).float()[active].mean(1).sum().item(); st["n_base"] += int(active.sum())
            for v in range(NMEM):
                st["seen_mem"][v] += int(((env.M == v) & active[:, None]).sum())
        aw, am = policy(env)
        old = env.acc.clone(); oldM = env.M.clone()
        ch, i = env.apply(aw, am)
        env.acc = acc_of(env.W, env.Y)
        if record:
            m = ch & active
            st["changes"] += int(m.sum())
            st["helped"] += int((m & (env.acc > old)).sum()); st["hurt"] += int((m & (env.acc < old)).sum())
            st["neutral"] += int((m & (env.acc == old)).sum()); st["hidden"] += int((m & (i < 20)).sum())
            ar = torch.arange(env.B, device=dev)
            st["undo"] += int((m & (t - last[ar, i] <= 4)).sum())
            last[ar[m], i[m]] = t
            st["mem_writes"] += int(((env.M != oldM).any(1) & active).sum())
            for v in range(NMEM):
                st["change_given_mem"][v] += int((m & (oldM[ar, i] == v)).sum())
        first[(env.acc == 1) & (first < 0)] = t + 1
    solved = first > 0
    res = dict(solved=solved.float().mean().item(), final_acc=env.acc.mean().item(),
               steps_to_solve=first[solved].float().mean().item() if solved.any() else None)
    if record:
        c = max(st["changes"], 1)
        res.update(changes_per_episode=st["changes"] / env.B, helped=st["helped"] / c, hurt=st["hurt"] / c,
                   neutral=st["neutral"] / c, undo_within_4_steps=st["undo"] / c, hidden_layer_share=st["hidden"] / c,
                   base_rate_helpful_change=st["base_helpful"] / max(st["n_base"], 1),
                   mem_writes_per_step=st["mem_writes"] / max(st["n_base"], 1),
                   p_change_given_memory_value=[st["change_given_mem"][v] / max(st["seen_mem"][v], 1) for v in range(NMEM)])
    return res


def random_policy(env):
    return torch.randint(0, NA_W - 1, (env.B,), device=dev), torch.full((env.B,), NA_M - 1, device=dev)


def oracle_policy(env):
    C, ids = all_changes(env.W)
    ca = acc_of(C.flatten(0, 1), env.Y.repeat_interleave(C.shape[1], 0)).view(env.B, -1)
    best = (ca + 1e-3 * torch.rand_like(ca)).argmax(1)           # best change, random tie-break
    return ids[torch.arange(env.B, device=dev), best], torch.full((env.B,), NA_M - 1, device=dev)


def agent_policy(agent, greedy):
    def pol(env):
        lw, lm, _ = agent(env.obs())
        if greedy: return lw.argmax(1), lm.argmax(1)
        return Categorical(logits=lw).sample(), Categorical(logits=lm).sample()
    return pol


# ---------------------------------------------------------------- PPO
def main():
    test_Y = new_tasks(2048, torch.Generator(device=dev).manual_seed(999))
    log = open(os.path.join(OUT, "log.txt"), "a")
    def say(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()
    say(f"=== {a.kind} | obs {NOBS} raw numbers | actions: {NA_W} weight x {NA_M} memory | device {dev}")
    base = {"random changes": evaluate(random_policy, test_Y, record=True),
            "oracle hill-climber (cheats)": evaluate(oracle_policy, test_Y, record=True)}
    for n, r in base.items():
        say(f"baseline {n:30s}: solved {r['solved'] * 100:5.1f}% | final acc {r['final_acc'] * 100:5.1f}% | "
            f"steps to solve {r['steps_to_solve']} | helpful-change base rate {r['base_rate_helpful_change'] * 100:.1f}%")
    agent = Agent().to(dev)
    opt = torch.optim.Adam(agent.parameters(), lr=a.lr, eps=1e-5)
    env = Env(a.envs)
    R, B = a.rollout, a.envs
    obs_b = torch.zeros(R, B, NOBS, device=dev)
    aw_b = torch.zeros(R, B, dtype=torch.long, device=dev); am_b = torch.zeros_like(aw_b)
    lp_b, v_b, r_b, d_b = (torch.zeros(R, B, device=dev) for _ in range(4))
    hist, t0 = [], time.time()
    for it in range(1, a.iters + 1):
        for g in opt.param_groups: g["lr"] = a.lr * (1 - (it - 1) / a.iters)
        with torch.no_grad():
            for s in range(R):
                o = env.obs(); lw, lm, v = agent(o)
                dw, dm = Categorical(logits=lw), Categorical(logits=lm)
                aw, am = dw.sample(), dm.sample()
                obs_b[s], aw_b[s], am_b[s], lp_b[s], v_b[s] = o, aw, am, dw.log_prob(aw) + dm.log_prob(am), v
                r, d = env.step(aw, am)
                r_b[s], d_b[s] = r, d.float()
            nv = agent(env.obs())[2]
            adv = torch.zeros_like(r_b); last = torch.zeros(B, device=dev)
            for s in reversed(range(R)):
                nxt = nv if s == R - 1 else v_b[s + 1]
                nd = 1 - d_b[s]
                delta = r_b[s] + 0.99 * nxt * nd - v_b[s]
                last = delta + 0.99 * 0.95 * nd * last
                adv[s] = last
            ret = adv + v_b
        O, AW, AM, LP, ADV, RET = (t.flatten(0, 1) for t in (obs_b, aw_b, am_b, lp_b, adv, ret))
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        n, mb = O.shape[0], 8192
        for _ in range(4):
            perm = torch.randperm(n, device=dev)
            for k in range(0, n, mb):
                j = perm[k:k + mb]
                lw, lm, v = agent(O[j])
                dw, dm = Categorical(logits=lw), Categorical(logits=lm)
                lp = dw.log_prob(AW[j]) + dm.log_prob(AM[j])
                ratio = (lp - LP[j]).exp()
                pl = -torch.min(ratio * ADV[j], ratio.clamp(0.8, 1.2) * ADV[j]).mean()
                loss = pl + 0.5 * ((v - RET[j]) ** 2).mean() - 0.01 * (dw.entropy() + dm.entropy()).mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5); opt.step()
        if it % a.eval_every == 0 or it == 1:
            rec = it % (a.eval_every * 4) == 0 or it == a.iters
            g_ = evaluate(agent_policy(agent, True), test_Y, record=rec)
            s_ = evaluate(agent_policy(agent, False), test_Y)
            tr = sum(env.ep_solved[-5000:]) / max(len(env.ep_solved[-5000:]), 1)
            el = time.time() - t0
            msg = (f"it {it:5d} | train solve {tr * 100:5.1f}% | held-out greedy: solved {g_['solved'] * 100:5.1f}% "
                   f"acc {g_['final_acc'] * 100:5.1f}% steps {g_['steps_to_solve']} | sampled: solved {s_['solved'] * 100:5.1f}% "
                   f"| {el / it:.2f}s/it ETA {el / it * (a.iters - it) / 60:.0f} min")
            if rec:
                msg += (f"\n      behaviour: {g_['changes_per_episode']:.1f} changes/episode | helped {g_['helped'] * 100:.0f}% "
                        f"hurt {g_['hurt'] * 100:.0f}% neutral {g_['neutral'] * 100:.0f}% (random change helps "
                        f"{g_['base_rate_helpful_change'] * 100:.0f}%) | undo within 4 steps {g_['undo_within_4_steps'] * 100:.0f}% "
                        f"| hidden-layer share {g_['hidden_layer_share'] * 100:.0f}% | memory writes/step {g_['mem_writes_per_step']:.2f} "
                        f"| P(change | memory value) {[round(x, 3) for x in g_['p_change_given_memory_value']]}")
            say(msg)
            hist.append(dict(it=it, greedy=g_, sampled=s_, train_solve=tr))
            torch.save(agent.state_dict(), os.path.join(OUT, "agent.pt"))
            json.dump(dict(args=vars(a), baselines=base, history=hist), open(os.path.join(OUT, "results.json"), "w"), indent=1)
    say("done")


if __name__ == "__main__":
    main()
