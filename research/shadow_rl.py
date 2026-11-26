"""
shadow_rl.py - let an RL agent invent a training rule for a tiny binary network.

Network : 4 inputs -> 4 hidden -> 2 outputs, weights +-1, each neuron also has a bias input (+1) -> 30 weights.
          neuron output = sign(sum_i w_i x_i)  (5 terms of +-1 -> the sum is odd, never 0)
Shadow  : every binary weight has an int4 shadow s in [-8, 7]; w = +1 if s >= 0 else -1.
Data    : the full truth table (16 rows); target = a random "teacher" network of the same shape (always solvable).
Agent   : ONE small policy shared by all 30 weights (so what it learns is a rule). Each step (one truth-table row)
          it looks at local facts for every weight and nudges that weight's shadow by -2..+2.
          It is never given gradients, the teacher, or which flip would help.
Reward  : truth-table accuracy at the end of the episode (+ bonus if the task is solved exactly).
Search  : evolution strategies (OpenAI-ES style policy search), antithetic, rank-normalised.

Features per weight (14):
  0 is_output_layer | 1 input bit x | 2 weight w | 3 shadow/8 | 4 neuron margin (pre-activation/5) | 5 neuron output
  output layer : 6 target of this neuron | 7 error of this neuron ((target-output)/2: -1, 0, +1)
  hidden layer : 8..13 for each of the 2 output neurons: its error, the weight from this hidden neuron to it, its margin
"""
import argparse, itertools, json, os, time
import numpy as np
import torch

torch.set_num_threads(6)
X = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=4)))      # 16 x 4
X5 = torch.cat([X, torch.ones(16, 1)], 1)                               # + bias input
NF, NA, H = 14, 5, 32                                                   # features, actions (-2..2), hidden units
DELTAS = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
sgn = lambda t: torch.where(t >= 0, 1.0, -1.0)


def forward(w1, w2):                       # w1 (N,4,5), w2 (N,2,5) of +-1 -> all 16 rows at once
    hp = torch.einsum("si,nji->nsj", X5, w1)
    h = sgn(hp)
    h5 = torch.cat([h, torch.ones(h.shape[0], 16, 1)], 2)
    op = torch.einsum("nsi,nki->nsk", h5, w2)
    return hp, h, h5, op, sgn(op)


def make_tasks(n, seed):
    g = torch.Generator().manual_seed(seed); out = []
    while sum(len(t) for t in out) < n:
        w1, w2 = sgn(torch.randn(4 * n, 4, 5, generator=g)), sgn(torch.randn(4 * n, 2, 5, generator=g))
        Y = forward(w1, w2)[-1]
        ok = (Y.std(1) > 0).all(1)                        # skip tasks where an output is constant
        out.append(Y[ok])
    return torch.cat(out)[:n]


def features(S1, S2, Y, s):
    w1, w2 = sgn(S1), sgn(S2)
    hp, h, h5, op, o = forward(w1, w2)
    N = S1.shape[0]
    e = (Y[:, s] - o[:, s]) / 2                                            # (N,2)
    fo = torch.zeros(N, 2, 5, NF)
    fo[..., 0] = 1; fo[..., 1] = h5[:, s, None, :]; fo[..., 2] = w2; fo[..., 3] = S2 / 8
    fo[..., 4] = op[:, s, :, None] / 5; fo[..., 5] = o[:, s, :, None]
    fo[..., 6] = Y[:, s, :, None]; fo[..., 7] = e[:, :, None]
    fh = torch.zeros(N, 4, 5, NF)
    fh[..., 1] = X5[s]; fh[..., 2] = w1; fh[..., 3] = S1 / 8
    fh[..., 4] = hp[:, s, :, None] / 5; fh[..., 5] = h[:, s, :, None]
    for k in range(2):
        fh[..., 8 + 3 * k] = e[:, k, None, None]
        fh[..., 9 + 3 * k] = w2[:, k, :4, None]                             # weight hidden j -> output k
        fh[..., 10 + 3 * k] = op[:, s, k, None, None] / 5
    return torch.cat([fh.reshape(N, 20, NF), fo.reshape(N, 10, NF)], 1)     # (N, 30, NF)


def accuracy(S1, S2, Y):
    return (forward(sgn(S1), sgn(S2))[-1] == Y).float().mean((1, 2))


# ---------------------------------------------------------------- policy (an MLP shared by every weight)
SHAPES = [(NF, H), (H,), (H, H), (H,), (H, NA), (NA,)]
D = sum(int(np.prod(s)) for s in SHAPES)


def unflat(theta):                          # theta (P, D) -> list of (P, *shape)
    out, i = [], 0
    for s in SHAPES:
        n = int(np.prod(s)); out.append(theta[:, i:i + n].reshape(theta.shape[0], *s)); i += n
    return out


def mlp_policy(theta):
    W1, b1, W2, b2, W3, b3 = unflat(theta)
    def act(f):                             # f (P, M, NF) -> delta (P, M)
        z = torch.tanh(torch.bmm(f, W1) + b1[:, None])
        z = torch.tanh(torch.bmm(z, W2) + b2[:, None])
        return DELTAS[(torch.bmm(z, W3) + b3[:, None]).argmax(-1)]
    return act


def run_episode(policy, Y, P, epochs=8, seed=0, record=False):
    """Y: (P*E, 16, 2). Returns final accuracy per network, mean accuracy of the last epoch, and optional logs."""
    N = Y.shape[0]; E = N // P
    g = torch.Generator().manual_seed(seed)
    S1 = torch.randint(-2, 2, (N, 4, 5), generator=g).float()          # shadows start near the flip point
    S2 = torch.randint(-2, 2, (N, 2, 5), generator=g).float()
    late, log = [], []
    for ep in range(epochs):
        for s in torch.randperm(16, generator=g).tolist():
            f = features(S1, S2, Y, s)
            d = policy(f.reshape(P, E * 30, NF)).reshape(N, 30)
            if record:
                log.append((f.clone(), d.clone(), S1.clone(), S2.clone()))
            S1 = (S1 + d[:, :20].reshape(N, 4, 5)).clamp(-8, 7)
            S2 = (S2 + d[:, 20:].reshape(N, 2, 5)).clamp(-8, 7)
            if ep == epochs - 1:
                late.append(accuracy(S1, S2, Y))
    return accuracy(S1, S2, Y), torch.stack(late).mean(0), (log, S1, S2)


def reward(final, late):
    return late + 0.25 * (final == 1).float()


# ---------------------------------------------------------------- baselines (hand-written, for comparison only)
def const_policy(fn):
    return lambda f: fn(f)

def noop(f): return torch.zeros(f.shape[:2])
def random_rule(f): return DELTAS[torch.randint(0, 5, f.shape[:2])]
def chain_guess(f):
    """hand-written 'binary chain rule': output weights move shadow toward x*error (perceptron);
       hidden weights get blame = sum_k error_k * w_jk, only when the hidden neuron is near its threshold"""
    out = f[..., 0] == 1
    d_out = f[..., 7] * f[..., 1]
    blame = f[..., 8] * f[..., 9] + f[..., 11] * f[..., 12]
    near = f[..., 4].abs() <= 0.21                                           # |pre-activation| == 1
    d_hid = torch.sign(blame) * f[..., 1] * near
    return torch.where(out, d_out, d_hid)


def evaluate(policy, Y, P=1, seed=123):
    final, late, _ = run_episode(policy, Y, P, seed=seed)
    return dict(final_acc=final.mean().item(), solved=(final == 1).float().mean().item(), last_epoch_acc=late.mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=400)
    ap.add_argument("--pop", type=int, default=64)       # antithetic pairs x 2
    ap.add_argument("--tasks", type=int, default=32)     # tasks per candidate per generation
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "shadow_rl"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    test_Y = make_tasks(512, seed=999)                    # held-out tasks, never used for training
    base = {n: evaluate(p, test_Y) for n, p in [("do nothing", noop), ("random nudges", random_rule),
                                                 ("hand-written chain-rule guess", chain_guess)]}
    for n, r in base.items():
        print(f"baseline {n:30s}: final acc {r['final_acc'] * 100:5.1f}% | solved {r['solved'] * 100:5.1f}%", flush=True)
    torch.manual_seed(0)
    theta = torch.randn(D) * 0.1
    m, v = torch.zeros(D), torch.zeros(D)
    hist, best = [], (-1, None)
    t0 = time.time()
    for gen in range(1, a.gens + 1):
        half = a.pop // 2
        eps = torch.randn(half, D)
        Th = torch.cat([theta + a.sigma * eps, theta - a.sigma * eps])
        Y = make_tasks(a.tasks, seed=gen).repeat(a.pop, 1, 1)              # same tasks for every candidate
        final, late, _ = run_episode(mlp_policy(Th), Y, a.pop, seed=gen)
        R = reward(final, late).reshape(a.pop, a.tasks).mean(1)
        rank = torch.empty_like(R); rank[R.argsort()] = torch.arange(a.pop, dtype=torch.float)
        rank = rank / (a.pop - 1) - 0.5
        grad = ((rank[:half] - rank[half:])[:, None] * eps).sum(0) / (a.pop * a.sigma)
        m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad ** 2
        theta = theta + a.lr * (m / (1 - 0.9 ** gen)) / ((v / (1 - 0.999 ** gen)).sqrt() + 1e-8)
        if gen % 20 == 0 or gen == 1:
            r = evaluate(mlp_policy(theta[None]), test_Y)
            hist.append((gen, r)); el = time.time() - t0
            print(f"gen {gen:4d} | train reward {R.mean():.3f} | held-out: final acc {r['final_acc'] * 100:5.1f}% "
                  f"solved {r['solved'] * 100:5.1f}% | {el / gen:.2f}s/gen ETA {el / gen * (a.gens - gen) / 60:.1f} min", flush=True)
            if r["final_acc"] > best[0]:
                best = (r["final_acc"], theta.clone())
    torch.save({"theta": best[1], "last": theta, "hist": hist, "baselines": base}, os.path.join(a.out, "agent.pt"))
    print("saved", os.path.join(a.out, "agent.pt"), flush=True)


if __name__ == "__main__":
    main()
