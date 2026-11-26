"""
gemma_lb_tpu.py - LittleBit-2 QAT of Gemma 4 E2B (text decoder) on a Kaggle TPU v5e-8, resumable.

Same algorithm as gemma_lb_train.py (the 2x T4 run): official LittleBitLinear + Joint-ITQ init, SmoothSign, fused
forward, loss = KL(batchmean) through the soft-capped tied head + 10 * sum of per-layer hidden MSE, AdamW +
warmup/cosine, frozen embeddings/head, teacher = the original model.

TPU differences:
  * one process drives all 8 chips with XLA SPMD: every big 2-D weight (student and teacher) is sharded across the
    chips (FSDP style, the compiler inserts the gathers), each batch is split over the chips, optimizer state follows
    the sharded parameters
  * bf16 instead of fp16 (no overflow risk); teacher in bf16; student body under bf16 autocast, LittleBit matmuls fp32
  * the per-layer-embedding (PLE) table and the tied embedding live on every chip; the PLE lookup runs on the TPU
  * the student shares the teacher's (frozen) embedding/head tensor
  * fixed shapes everywhere (no recompiles): batches, eval windows, sampling with a fixed 128-token buffer
  * data is prepared one batch ahead in a background thread
  * runs on plain CPU too (no torch_xla): `--tiny` is a local test with a toy Gemma 4
"""
import argparse, copy, gc, glob, json, math, os, queue, sys, threading, time


def str2bool(v):
    return str(v).lower() in ("1", "true", "t", "yes", "y")


ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="LittleBit")
ap.add_argument("--model_id", default="google/gemma-4-E2B-it")
ap.add_argument("--bits", type=float, default=0.3)
ap.add_argument("--seqlen", type=int, default=1024)
ap.add_argument("--batch", type=int, default=32, help="sequences per micro-step, whole machine (split over the chips)")
ap.add_argument("--accum", type=int, default=1)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--warmup_steps", type=int, default=100)
ap.add_argument("--total_tokens", type=float, default=300e6, help="length of the whole LR schedule (all sessions)")
ap.add_argument("--l2l", type=float, default=10.0)
ap.add_argument("--quant_func", default="SmoothSign")
ap.add_argument("--residual", type=str2bool, default=True)
ap.add_argument("--itq", type=str2bool, default=True)
ap.add_argument("--itq_iter", type=int, default=50)
ap.add_argument("--kv_factor", type=float, default=1.0)
ap.add_argument("--chat_frac", type=float, default=0.8, help="share of training tokens from UltraChat")
ap.add_argument("--eval_windows", type=int, default=8)
ap.add_argument("--eval_every", type=int, default=250, help="optimizer steps")
ap.add_argument("--log_every", type=int, default=10)
ap.add_argument("--ckpt_minutes", type=float, default=45)
ap.add_argument("--hours", type=float, default=8.3, help="save and stop after this much wall time")
ap.add_argument("--max_steps", type=int, default=0, help="stop after this many steps this session (0 = no limit)")
ap.add_argument("--resume", default="auto", help="auto | none | path to last.pt")
ap.add_argument("--kd_chunk", type=int, default=64, help="sequence positions per head-KD chunk")
ap.add_argument("--gen_tokens", type=int, default=48)
ap.add_argument("--mm_precision", default="high", help="XLA fp32 matmul precision: default | high | highest")
ap.add_argument("--teacher_ppl", default="wiki=126.0,chat=64.0", help="expected teacher PPL (from the T4 runs)")
ap.add_argument("--out", default="outputs")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--tiny", action="store_true")
args = ap.parse_args()
T_START = time.time()

sys.path.insert(0, os.path.abspath(args.repo))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    import torch_xla.distributed.spmd as xs
    XLA = not args.tiny
except ImportError:
    XLA = False
if XLA:
    xr.use_spmd()
    DEV = torch_xla.device()
    NDEV = xr.global_runtime_device_count()
    MESH = xs.Mesh(np.arange(NDEV), (NDEV, 1), ("fsdp", "model"))
    try:
        torch_xla.backends.set_mat_mul_precision(args.mm_precision)
    except Exception as e:
        print("matmul precision not set:", e)
    AC = "xla"
else:
    DEV, NDEV, MESH, AC = torch.device("cpu"), 1, None, "cpu"


def sync():
    if XLA: torch_xla.sync()


def shard(t, spec):
    if XLA: xs.mark_sharding(t, MESH, spec)
    return t


def shard_batch(t):                                       # split dim 0 over the chips
    return shard(t, ("fsdp",) + (None,) * (t.dim() - 1)) if t.shape[0] % NDEV == 0 else t


from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import (Gemma4ForCausalLM, Gemma4TextRotaryEmbedding,
                                                        Gemma4TextScaledWordEmbedding)
from quantization.utils.quant_util import apply_littlebit_patch
from quantization.modules import LittleBitLinear


def fused_forward(self, x):
    """official LittleBitLinear.forward with the scales folded into the sign matrices (verified equal, smoke v3)"""
    shp = x.shape
    with torch.autocast(AC, enabled=False):
        q = self.quantize
        Vs = [q(self.V.float()) * self.v2.float()]
        Us = [q(self.U.float()) * (self.v1.float() * self.u2.float()) * self.u1.float().t()]
        if self.residual:
            Vs.append(q(self.V_R.float()) * self.v2_R.float())
            Us.append(q(self.U_R.float()) * (self.v1_R.float() * self.u2_R.float()) * self.u1_R.float().t())
        Vs, Us = (torch.cat(Vs, 0), torch.cat(Us, 1)) if len(Vs) > 1 else (Vs[0], Us[0])
        y = (x.reshape(-1, shp[-1]).float() @ Vs.t()) @ Us.t()
        if self.bias is not None:
            y = y + self.bias.float()
    return y.reshape(*shp[:-1], self.out_features).to(x.dtype)


LittleBitLinear.forward = fused_forward

torch.manual_seed(args.seed)
os.makedirs(args.out, exist_ok=True)
LOG = open(os.path.join(args.out, "log.txt"), "a", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


def mem():
    """peak / limit GB on chip 0"""
    if not XLA: return "-"
    try:
        m = xm.get_memory_info(DEV)
        return f"{m.get('peak_bytes_used', m.get('bytes_used', 0)) / 2**30:.1f}/{m.get('bytes_limit', 0) / 2**30:.0f}"
    except Exception:
        return "?"


def compiles():
    if not XLA: return 0
    try:
        import torch_xla.debug.metrics as met
        d = met.metric_data("CompileTime"); return d[0] if d else 0
    except Exception:
        return -1


# ----------------------------------------------------------------------------------------- weights
def tiny_config():
    return Gemma4TextConfig(
        vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=5, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, global_head_dim=32, hidden_size_per_layer_input=8,
        vocab_size_per_layer_input=512, num_kv_shared_layers=2, use_double_wide_mlp=True, sliding_window=16,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "full_attention"],
        final_logit_softcapping=30.0, hidden_activation="gelu_pytorch_tanh", bos_token_id=2, eos_token_id=1)


PLE_KEY = "model.language_model.embed_tokens_per_layer.weight"


def ple_from_file(path):
    """the 262144 x 8960 bf16 PLE table read from the safetensors file"""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(n))
    info = hdr[PLE_KEY]
    assert info["dtype"] == "BF16", info["dtype"]
    s, _ = info["data_offsets"]
    mm = np.memmap(path, dtype=np.int16, mode="r", offset=8 + n + s, shape=tuple(info["shape"]))
    return torch.from_numpy(np.ascontiguousarray(mm)).view(torch.bfloat16)


def load_source():
    """-> text config, text state dict (CPU), PLE table (CPU bf16), tokenizer"""
    if args.tiny:
        torch.manual_seed(0)
        cfg = tiny_config()
        ref = Gemma4ForCausalLM(cfg).eval()
        with torch.no_grad():
            for n, p in ref.named_parameters():
                if "norm" in n: p.normal_(1.0, 0.2)
            for l in ref.model.layers: l.layer_scalar.fill_(0.7)
        sd = {k: v.clone() for k, v in ref.state_dict().items() if "embed_tokens_per_layer" not in k and k != "lm_head.weight"}
        torch.manual_seed(args.seed)
        return cfg, sd, ref.model.embed_tokens_per_layer.weight.detach().to(torch.bfloat16).clone(), None
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer
    cfg = AutoConfig.from_pretrained(args.model_id).get_text_config()
    path = hf_hub_download(args.model_id, "model.safetensors")
    sd = {}
    with safe_open(path, framework="pt") as f:
        for k in f.keys():
            if k.startswith("model.language_model.") and k != PLE_KEY:
                sd["model." + k[len("model.language_model."):]] = f.get_tensor(k)
    return cfg, sd, ple_from_file(path), AutoTokenizer.from_pretrained(args.model_id)


def build(cfg, sd, dtype):
    """Gemma4ForCausalLM without the PLE table (vocab 1 placeholder), weights from sd, on the CPU."""
    c = copy.deepcopy(cfg)
    c.vocab_size_per_layer_input = 1
    with torch.device("meta"):
        m = Gemma4ForCausalLM(c)
    missing, unexpected = m.load_state_dict({k: v.to(dtype) for k, v in sd.items()}, strict=False, assign=True)
    missing = [k for k in missing if k not in ("lm_head.weight", "model.embed_tokens_per_layer.weight")]
    unexpected = [k for k in unexpected if not any(s in k for s in (".k_proj.", ".v_proj.", ".k_norm.", ".v_norm."))]
    assert not missing and not unexpected, f"missing {missing[:5]} unexpected {unexpected[:5]}"
    m.lm_head.weight = m.model.embed_tokens.weight
    m.model.embed_tokens_per_layer.weight = nn.Parameter(torch.zeros(1, cfg.num_hidden_layers *
                                                         cfg.hidden_size_per_layer_input, dtype=dtype), requires_grad=False)
    m.model.rotary_emb = Gemma4TextRotaryEmbedding(c)
    for mod in m.modules():
        if isinstance(mod, Gemma4TextScaledWordEmbedding):
            mod.embed_scale = torch.tensor(mod.scalar_embed_scale)
    bad = [n for n, t in list(m.named_parameters()) + list(m.named_buffers()) if t.is_meta]
    assert not bad, f"still on meta: {bad[:5]}"
    m.config.use_cache = False
    return m


def shard_model(m):
    """FSDP-style: shard every big 2-D parameter over the chips (dim 0 if it divides, else dim 1); embeddings stay
    replicated (the head matmul and the lookup want them whole)"""
    n_sh = 0
    for n, p in m.named_parameters():
        if "embed_tokens" in n or "lm_head" in n or p.dim() != 2:
            continue
        if p.shape[0] % NDEV == 0 and p.shape[0] >= 8 * NDEV:
            SPECS[p] = ("fsdp", None)
        elif p.shape[1] % NDEV == 0 and p.shape[1] >= 8 * NDEV:
            SPECS[p] = (None, "fsdp")
        else:
            continue
        shard(p, SPECS[p]); n_sh += 1
    return n_sh


SPECS = {}                                                         # parameter -> its sharding (for optimizer state)


def shard_opt_state(opt):
    """create / re-place the AdamW moments with the same sharding as their parameter (else every chip holds all)"""
    for g in opt.param_groups:
        for p in g["params"]:
            st = opt.state[p]
            if not st:
                st["step"] = torch.tensor(0.0)
                st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            if p in SPECS:
                for k in ("exp_avg", "exp_avg_sq"):
                    if st[k].device != p.device: st[k] = st[k].to(p.device)
                    shard(st[k], SPECS[p])


class PLE:
    """per-layer embedding lookup on the device: table[ids] * sqrt(256) -> (B, T, layers, 256)"""
    def __init__(self, table, cfg):
        self.t, self.L, self.d = table.to(DEV), cfg.num_hidden_layers, cfg.hidden_size_per_layer_input
        self.scale = float(self.d) ** 0.5

    def __call__(self, ids, dtype):
        return (F.embedding(ids, self.t).to(dtype) * self.scale).view(*ids.shape, self.L, self.d)


def body(model, ids, ple_x, hidden=False, emb_dtype=None):
    emb = model.model.embed_tokens(ids)
    dt = emb_dtype or emb.dtype
    return model.model(inputs_embeds=emb.to(dt), per_layer_inputs=ple_x.to(dt), output_hidden_states=hidden,
                       use_cache=False)


def head(h, E, cap):
    z = (h.to(E.dtype) @ E.t()).float()
    return torch.tanh(z / cap) * cap if cap else z


# ----------------------------------------------------------------------------------------- data
def c4_docs(skip, split="train"):
    from datasets import load_dataset
    ds = load_dataset("allenai/c4", "en", split=split, streaming=True)
    for ex in ds.skip(skip) if skip else ds:
        yield [BOS] + TOK(ex["text"], add_special_tokens=False).input_ids


def chat_docs(skip, split="train_sft"):
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=split, streaming=True)
    for ex in ds.skip(skip) if skip else ds:
        try:
            t = TOK.apply_chat_template(ex["messages"], tokenize=False)
        except Exception:
            yield []; continue
        ids = TOK(t, add_special_tokens=False).input_ids
        yield ids if ids and ids[0] == BOS else [BOS] + ids


def toy_docs(skip, split="train"):
    g = torch.Generator().manual_seed(1 if split == "train" else 2)
    i = 0
    while True:
        base = torch.arange(300) % 97 + 3
        noise = torch.randint(3, 512, base.shape, generator=g)
        d = torch.where(torch.rand(base.shape, generator=g) < 0.1, noise, base).tolist()
        if i >= skip: yield d
        i += 1


class Mixer:
    """packs documents from several streamed sources into windows [BOS] + (L-1) tokens, keeping each source's share
    of the tokens drawn in this session at its target fraction. State = documents/tokens consumed per source
    (the partly used buffer is dropped on resume)."""
    def __init__(self, sources, state=None):
        self.src = sources                                       # name -> (doc generator factory, fraction)
        self.state = copy.deepcopy(state) if state else {}
        for n in sources: self.state.setdefault(n, dict(docs=0, tokens=0, epochs=0))
        self.it = {n: self.src[n][0](self.state[n]["docs"]) for n in sources}
        self.base = {n: self.state[n]["tokens"] for n in sources}
        self.buf = []

    def _doc(self, n):
        for attempt in range(10):
            try:
                ids = next(self.it[n]); break
            except StopIteration:
                log(f"data: source {n} exhausted, starting it again")
                self.state[n].update(docs=0, epochs=self.state[n]["epochs"] + 1)
                self.it[n] = self.src[n][0](0)
            except Exception as e:                               # network hiccup while streaming
                w = min(120, 5 * 2 ** attempt)
                log(f"data: source {n} error {type(e).__name__}: {str(e)[:100]} - retry in {w}s")
                time.sleep(w)
                self.it[n] = self.src[n][0](self.state[n]["docs"])
        else:
            raise RuntimeError(f"source {n} keeps failing")
        self.state[n]["docs"] += 1; self.state[n]["tokens"] += len(ids)
        self.empty = 0 if ids else getattr(self, "empty", 0) + 1
        if self.empty > 1000:
            raise RuntimeError(f"source {n} gives only empty documents (chat template failing?)")
        return ids

    def window(self, L):
        while len(self.buf) < L:
            n = min(self.src, key=lambda k: (self.state[k]["tokens"] - self.base[k]) / self.src[k][1])
            self.buf.extend(self._doc(n))
        k = L if self.buf[0] == BOS else L - 1                  # a document starts here: no double <bos>
        w = ([] if k == L else [BOS]) + self.buf[:k]; del self.buf[:k]
        return w

    def batch(self, n, L):
        return torch.tensor([self.window(L) for _ in range(n)], dtype=torch.long)


class Prefetch:
    """builds the next batches in a background thread; each comes with the Mixer state right after it"""
    def __init__(self, mixer, n, L, depth=3):
        self.q, self.m = queue.Queue(depth), mixer
        self.err = None
        def run():
            try:
                while True:
                    x = mixer.batch(n, L)
                    self.q.put((x, copy.deepcopy(mixer.state)))
            except Exception as e:
                self.err = e; self.q.put(None)
        threading.Thread(target=run, daemon=True).start()

    def get(self):
        it = self.q.get()
        if it is None: raise RuntimeError(f"data thread failed: {self.err!r}")
        return it


def eval_sets():
    """fixed eval windows: WikiText-2 test (same as the smoke test) and held-out UltraChat test conversations"""
    if args.tiny:
        m = Mixer({"toy": (lambda s: toy_docs(s, "test"), 1.0)})
        return {"toy": torch.tensor([m.window(128) for _ in range(args.eval_windows)])}
    from datasets import load_dataset
    text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
    ids = TOK(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    L = 2048; n = ids.numel() // (L - 1)
    b = ids[: n * (L - 1)].view(n, L - 1)
    wiki = torch.cat([torch.full((n, 1), BOS, dtype=b.dtype), b], 1)[: args.eval_windows]
    m = Mixer({"chat": (lambda s: chat_docs(s, "test_sft"), 1.0)})
    chat = torch.tensor([m.window(1024) for _ in range(args.eval_windows)])
    return {"wiki": wiki, "chat": chat}


# ----------------------------------------------------------------------------------------- eval
@torch.no_grad()
def ppl(model, windows, student):
    """all windows in one batch (split over the chips); NLL summed on the device, one transfer at the end"""
    was = model.training; model.eval()
    E, cap = model.lm_head.weight, model.config.final_logit_softcapping
    w = shard_batch(windows.to(DEV))
    with torch.autocast(AC, torch.bfloat16, enabled=student):
        h = body(model, w, PLE_(w, torch.float32 if student else torch.bfloat16),
                 emb_dtype=torch.float32 if student else None).last_hidden_state
    tot = torch.zeros((), device=DEV)
    T = w.shape[1] - 1
    for i in range(0, T, args.kd_chunk):
        j = min(i + args.kd_chunk, T)
        z = head(h[:, i:j], E, cap)
        tot = tot + F.cross_entropy(z.reshape(-1, z.shape[-1]), w[:, i + 1:j + 1].reshape(-1), reduction="sum")
    nll = tot.item()
    model.train(was)
    return math.exp(nll / (w.shape[0] * T)) if nll == nll else float("nan")


SAMPLE_LEN = 128


@torch.no_grad()
def sample(model, n, student):
    """greedy, with a fixed SAMPLE_LEN buffer so every step is the same compiled graph"""
    was = model.training; model.eval()
    E, cap = model.lm_head.weight, model.config.final_logit_softcapping
    buf = torch.zeros(1, SAMPLE_LEN, dtype=torch.long); p = PROMPT.numel(); buf[0, :p] = PROMPT
    n = min(n, SAMPLE_LEN - p)
    for _ in range(n):
        ids = buf.to(DEV)
        with torch.autocast(AC, torch.bfloat16, enabled=student):
            h = body(model, ids, PLE_(ids, torch.float32 if student else torch.bfloat16),
                     emb_dtype=torch.float32 if student else None).last_hidden_state[0]
        hp = h.index_select(0, torch.tensor([p - 1], device=DEV))
        nxt = head(hp, E, cap).argmax(-1).cpu().item()
        buf[0, p] = nxt; p += 1
        if nxt in EOS_IDS:
            break
    model.train(was)
    out = buf[0, PROMPT.numel():p]
    return TOK.decode(out) if TOK is not None else str(out.tolist())


def evaluate(model, student):
    return {k: round(ppl(model, w, student), 3) for k, w in EVALS.items()}


# ----------------------------------------------------------------------------------------- student
def make_student(E_shared):
    t0 = time.time()
    m = build(CFG, SD, torch.float32)
    del m.model.embed_tokens.weight                               # replaced by the teacher's tensor below
    m.model.embed_tokens.weight = nn.Parameter(torch.zeros(1, 1), requires_grad=False)
    m.lm_head.weight = m.model.embed_tokens.weight                # (lm_head is excluded from the LittleBit patch)
    for n, p in m.named_parameters():
        if "lm_head" in n or "embed" in n:
            p.requires_grad = False
    qa = argparse.Namespace(quant_func=args.quant_func, quant_mod="LittleBitLinear", residual=args.residual,
                            split_dim=1024, eff_bit=args.bits, min_split_dim=8, use_itq=args.itq,
                            itq_n_iter=args.itq_iter, kv_factor=args.kv_factor, model_id=args.model_id)
    m = apply_littlebit_patch(m, qa, do_train=True)               # SVD + Joint-ITQ init on the CPU
    lbs = [x for x in m.modules() if isinstance(x, LittleBitLinear)]
    nbit = sum(x.total_bit_usage for x in lbs); npar = sum(x.in_features * x.out_features for x in lbs)
    ntrain = sum(p.numel() for p in m.parameters() if p.requires_grad)
    log(f"[{args.bits} BPW] LittleBit layers {len(lbs)} | weights {npar / 1e9:.3f}B -> {nbit / 8 / 2**20:.1f} MB "
        f"({nbit / npar:.4f} bits/weight) | trainable {ntrain / 1e6:.0f}M | init {time.time() - t0:.0f}s")
    m = m.to(DEV)
    m.model.embed_tokens.weight = E_shared
    m.lm_head.weight = E_shared
    log(f"student on device: {shard_model(m)} sharded weights | chip 0 memory {mem()} GB")
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if XLA:                                                       # XLA-safe recomputation (plain checkpoint gets CSE'd away)
        import functools, inspect
        import torch_xla.utils.checkpoint as xc
        kw = {"use_reentrant": True} if "use_reentrant" in inspect.signature(xc.checkpoint).parameters else {}
        fn = functools.partial(xc.checkpoint, **kw)
        n = 0
        for mod in m.modules():
            if hasattr(mod, "_gradient_checkpointing_func"):
                mod._gradient_checkpointing_func = fn; n += 1
        m.enable_input_require_grads()                            # reentrant checkpoint needs inputs that require grad
        log(f"gradient checkpointing: torch_xla checkpoint {kw} on {n} modules")
    m.config.use_cache = False
    return m, dict(lb_layers=len(lbs), weights=npar, bits_per_weight=nbit / npar, lb_mb=nbit / 8 / 2**20)


class HeadKD(torch.autograd.Function):
    """sum over tokens of KL(teacher || student) through the soft-capped tied head, chunked along the sequence
    (batch stays split over the chips); the gradient is formed in forward"""
    @staticmethod
    def forward(ctx, hs, ht, E, cap, chunk):                       # hs, ht: B x T x D
        tot = torch.zeros((), device=hs.device, dtype=torch.float32)
        gs = []
        for i in range(0, hs.shape[1], chunk):
            zs = (hs[:, i:i + chunk].to(E.dtype) @ E.t()).float()
            zt = (ht[:, i:i + chunk].to(E.dtype) @ E.t()).float()
            ts = torch.tanh(zs / cap) if cap else None
            ls = F.log_softmax(ts * cap if cap else zs, -1)
            lt = F.log_softmax(torch.tanh(zt / cap) * cap if cap else zt, -1)
            pt = lt.exp()
            tot = tot + (pt * (lt - ls)).sum()
            dz = ls.exp() - pt
            if cap:
                dz = dz * (1 - ts * ts)
            gs.append((dz.to(E.dtype) @ E).to(hs.dtype))
        ctx.save_for_backward(torch.cat(gs, 1))
        return tot

    @staticmethod
    def backward(ctx, go):
        g, = ctx.saved_tensors
        return g * go.to(g.dtype), None, None, None, None


def to_cpu(o):
    if torch.is_tensor(o): return o.detach().cpu()
    if isinstance(o, dict): return {k: to_cpu(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return type(o)(to_cpu(v) for v in o)
    return o


def export(student, info, step, tokens):
    """packed inference checkpoint (signs packed by the official state_dict, scales bf16)"""
    from safetensors.torch import save_file
    d = os.path.join(args.out, f"gemma4_e2b_lb{args.bits}")
    os.makedirs(d, exist_ok=True)
    st = {k: v.detach().cpu().contiguous() for k, v in student.state_dict().items()
          if "embed_tokens" not in k and not k.startswith("lm_head")}
    st = {k: (v.to(torch.bfloat16) if v.dtype == torch.float32 and "packed" not in k else v) for k, v in st.items()}
    save_file(st, os.path.join(d, "model.safetensors"))
    json.dump(dict(model_id=args.model_id, eff_bit=args.bits, quant_func=args.quant_func, residual=args.residual,
                   use_itq=args.itq, itq_n_iter=args.itq_iter, kv_factor=args.kv_factor, split_dim=1024, min_split_dim=8,
                   step=step, train_tokens=tokens,
                   note="text decoder only; embed_tokens, lm_head (tied) and the PLE table are unchanged from model_id",
                   **info), open(os.path.join(d, "littlebit_config.json"), "w"), indent=2)
    CFG.to_json_file(os.path.join(d, "config.json"))


def find_resume():
    if args.resume == "none":
        return None
    if args.resume != "auto":
        return args.resume
    cands = glob.glob("/kaggle/input/**/ckpt/last.pt", recursive=True) + glob.glob(os.path.join(args.out, "ckpt", "last.pt"))
    best, best_step = None, -1
    for c in cands:
        try:
            m = json.load(open(os.path.join(os.path.dirname(c), "meta.json")))
            if m.get("bits", args.bits) != args.bits: continue
            s = m["step"]
        except Exception:
            s = 0
        if s > best_step:
            best, best_step = c, s
    return best


# ----------------------------------------------------------------------------------------- setup
log(f"device: {'TPU x %d (XLA SPMD)' % NDEV if XLA else 'CPU'} | torch {torch.__version__}"
    + (f" | torch_xla {torch_xla.__version__} | matmul precision {args.mm_precision}" if XLA else ""))
CFG, SD, PLE_T, TOK = load_source()
BOS = CFG.bos_token_id if TOK is None else TOK.bos_token_id
log(f"source loaded in {time.time() - T_START:.0f}s | decoder "
    f"{sum(v.numel() for k, v in SD.items() if 'embed' not in k) / 1e9:.3f}B | PLE table {tuple(PLE_T.shape)}")
if TOK is not None:
    _t = TOK.apply_chat_template([{"role": "user", "content": "Explain what a CPU does, in two sentences."}],
                                 add_generation_prompt=True, tokenize=False)
    PROMPT = TOK(_t, add_special_tokens=False, return_tensors="pt").input_ids[0]
    if PROMPT[0].item() != BOS:
        PROMPT = torch.cat([torch.tensor([BOS]), PROMPT])
    from transformers import GenerationConfig
    EOS_IDS = {TOK.eos_token_id}
    try:
        e = GenerationConfig.from_pretrained(args.model_id).eos_token_id
        EOS_IDS |= set(e if isinstance(e, list) else [e])
    except Exception:
        pass
else:
    PROMPT = torch.tensor([BOS] + list(range(3, 23))); EOS_IDS = {1}
EVALS = eval_sets()
assert args.batch % NDEV == 0 and args.eval_windows % NDEV == 0, "batch and eval windows must split over the chips"

PLE_ = PLE(PLE_T, CFG); del PLE_T; gc.collect()
teacher = build(CFG, SD, torch.bfloat16).to(DEV).eval()
for p in teacher.parameters():
    p.requires_grad = False
log(f"teacher on device: {shard_model(teacher)} sharded weights | chip 0 memory {mem()} GB")
E = teacher.model.embed_tokens.weight                              # shared, frozen, replicated
student, info = make_student(E)
del SD; gc.collect()
params = [p for p in student.parameters() if p.requires_grad]
pnames = [n for n, p in student.named_parameters() if p.requires_grad]
cap = CFG.final_logit_softcapping

tok_per_step = args.batch * args.accum * args.seqlen
TOTAL_STEPS = max(1, int(args.total_tokens // tok_per_step))
opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
wu = min(args.warmup_steps, max(1, TOTAL_STEPS // 10))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / wu if s < wu else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - wu) / max(1, TOTAL_STEPS - wu)))))

src = {"toy": (toy_docs, 1.0)} if args.tiny else {"c4": (c4_docs, 1 - args.chat_frac), "chat": (chat_docs, args.chat_frac)}
src = {k: v for k, v in src.items() if v[1] > 0}
step, tokens, hist, data_state = 0, 0, [], None
rp = find_resume()
if rp:
    ck = torch.load(rp, map_location="cpu", weights_only=True)
    assert ck["pnames"] == pnames and ck["bits"] == args.bits, "checkpoint is for a different model / bit width"
    with torch.no_grad():
        for p, v in zip(params, ck["params"]):
            p.copy_(v.to(DEV))
    opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
    step, tokens, hist, data_state = ck["step"], ck["tokens"], ck["hist"], ck["data"]
    log(f"RESUMED from {rp}: step {step}, {tokens:,} tokens so far, data {data_state}")
    del ck; gc.collect()
else:
    log("starting from the LittleBit-2 initialization (no checkpoint found)")
shard_opt_state(opt); sync()
mixer = Mixer(src, data_state)
if TOK is not None and step == 0:                                  # show what the training text looks like
    _m = Mixer(src)
    for _ in range(3):
        log("data sample: " + repr(TOK.decode(_m.window(args.seqlen)[:120]))[:400])
    del _m
log(f"plan: {NDEV} chip(s) x {args.batch // NDEV} seqs x accum {args.accum} x {args.seqlen} = {tok_per_step:,} tokens/step | "
    f"schedule {TOTAL_STEPS:,} steps = {args.total_tokens / 1e6:.0f}M tokens | lr {args.lr} | chat share {args.chat_frac}")

t0 = time.time()
tp = evaluate(teacher, False)
log(f"teacher PPL: {tp} ({time.time() - t0:.0f}s, chip 0 memory {mem()} GB)")
if not args.tiny and args.teacher_ppl:                             # the bf16/XLA teacher must match the T4 teacher
    exp = {k: float(v) for k, v in (kv.split("=") for kv in args.teacher_ppl.split(","))}
    bad = {k: (tp[k], v) for k, v in exp.items() if k in tp and abs(tp[k] / v - 1) > 0.05}
    assert not bad, f"teacher PPL off on TPU (got, expected): {bad} - stop and check the XLA path"
log(f"teacher sample: {sample(teacher, args.gen_tokens, False)!r}")
log(f"student PPL at step {step}: {evaluate(student, True)} | chip 0 memory {mem()} GB")
data_state = copy.deepcopy(mixer.state)
data = Prefetch(mixer, args.batch, args.seqlen)


def save_ckpt():
    d = os.path.join(args.out, "ckpt"); os.makedirs(d, exist_ok=True)
    t0 = time.time()
    torch.save(dict(params=[p.detach().cpu() for p in params], pnames=pnames, bits=args.bits, opt=to_cpu(opt.state_dict()),
                    sched=sched.state_dict(), step=step, tokens=tokens, hist=hist, data=data_state, args=vars(args)),
               os.path.join(d, "tmp.pt"))
    os.replace(os.path.join(d, "tmp.pt"), os.path.join(d, "last.pt"))
    json.dump(dict(step=step, tokens=tokens, bits=args.bits, data=data_state, total_steps=TOTAL_STEPS),
              open(os.path.join(d, "meta.json"), "w"))
    try:
        export(student, info, step, tokens)
    except Exception as e:                                         # keep training; the full state is already saved
        log(f"WARNING: inference export failed ({type(e).__name__}: {str(e)[:300]})")
    log(f"checkpoint saved at step {step} ({tokens / 1e6:.1f}M tokens) in {time.time() - t0:.0f}s")


def micro_step(x):
    x = shard_batch(x.to(DEV))
    with torch.no_grad():
        to = body(teacher, x, PLE_(x, torch.bfloat16), hidden=True)
        ht, hT = to.hidden_states[1:], to.last_hidden_state
    with torch.autocast(AC, torch.bfloat16):
        so = body(student, x, PLE_(x, torch.float32), hidden=True, emb_dtype=torch.float32)
    hs, hS = so.hidden_states[1:], so.last_hidden_state
    l2l = sum(F.mse_loss(a.float(), b.float()) for a, b in zip(hs, ht)) * args.l2l
    kd = HeadKD.apply(hS, hT.to(hS.dtype), E, cap, args.kd_chunk) / x.shape[0]
    ((kd + l2l) / args.accum).backward()
    return kd.detach(), l2l.detach()


teacher.eval(); student.train()
t_sess, tok_sess, t_ck, t_log, tok_log = time.time(), 0, time.time(), time.time(), 0
run_kd = run_l2l = run_gn = None; run_n = 0
stop, sess_steps = False, 0
while step < TOTAL_STEPS and not stop:
    t_step = time.time()
    for _ in range(args.accum):
        x, st = data.get()
        kd, l2l = micro_step(x)
        run_kd = kd / args.accum if run_kd is None else run_kd + kd / args.accum
        run_l2l = l2l / args.accum if run_l2l is None else run_l2l + l2l / args.accum
        sync()
        tok_sess += x.numel()
    data_state = st
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
    run_gn = gn if run_gn is None else run_gn + gn
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    sync()
    step += 1; tokens += tok_per_step; run_n += 1; sess_steps += 1
    if step % args.log_every == 0 or sess_steps <= 3:
        el = time.time() - t_sess
        rec = dict(step=step, tokens=tokens, kd=run_kd.item() / run_n, l2l=run_l2l.item() / run_n,
                   gn=run_gn.item() / run_n, lr=sched.get_last_lr()[0])
        hist.append(rec)
        log(f"step {step}/{TOTAL_STEPS} | {tokens / 1e6:.2f}M tok | kd {rec['kd']:.1f} l2l {rec['l2l']:.1f} gnorm {rec['gn']:.0f} "
            f"lr {rec['lr']:.2e} | {(tok_sess - tok_log) / (time.time() - t_log):.0f} tok/s (last step {time.time() - t_step:.1f}s) | "
            f"mem {mem()} GB | compiles {compiles()} | session {el / 3600:.2f} h")
        run_kd = run_l2l = run_gn = None; run_n = 0; t_log, tok_log = time.time(), tok_sess
    if step % args.eval_every == 0:
        t0 = time.time()
        r = evaluate(student, True); s = sample(student, args.gen_tokens, True)
        hist.append(dict(step=step, tokens=tokens, eval=r, sample=s))
        log(f"EVAL step {step} ({tokens / 1e6:.1f}M tokens): PPL {r} | sample {s!r} ({time.time() - t0:.0f}s)")
        t_log = time.time(); tok_log = tok_sess
    stop = time.time() - T_START > args.hours * 3600 or (args.max_steps and sess_steps >= args.max_steps)
    if stop or time.time() - t_ck > args.ckpt_minutes * 60 or sess_steps == 5:   # step 5: test the save path early
        save_ckpt(); t_ck = time.time(); t_log = time.time(); tok_log = tok_sess

if not stop:
    save_ckpt()
r = evaluate(student, True); s = sample(student, args.gen_tokens, True)
log(f"\n================ SESSION END ================\nstep {step}/{TOTAL_STEPS} | {tokens / 1e6:.1f}M tokens total "
    f"({tok_sess / 1e6:.1f}M this session at {tok_sess / (time.time() - t_sess):.0f} tok/s)\nPPL {r}\nsample {s!r}\n"
    + ("schedule finished" if step >= TOTAL_STEPS else
       "not finished: attach this run's output as input to the next session; it resumes automatically"))
json.dump(dict(step=step, tokens=tokens, final_eval=r, sample=s, hist=hist), open(os.path.join(args.out, "results.json"), "w"), indent=1)
os._exit(0)                                                        # the data thread is a daemon; do not wait for it
