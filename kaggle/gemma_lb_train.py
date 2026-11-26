"""
gemma_lb_train.py - long LittleBit-2 QAT run of Gemma 4 E2B (text decoder) on Kaggle 2x T4, resumable.

Same algorithm and pieces as gemma_lb.py (smoke test v3): official LittleBitLinear + Joint-ITQ init, SmoothSign,
fused forward, loss = KL(batchmean) through the soft-capped tied head + 10 * sum of per-layer hidden MSE,
AdamW + warmup/cosine, frozen embeddings/head, fp16 teacher, shared per-layer-embedding (PLE) lookup on the CPU.

New in v4:
  * --mode check : compares our teacher (custom loader, external PLE) with the stock Hugging Face model, same text
  * data parallel: run with `torchrun --nproc_per_node 2`; every GPU holds a teacher + a student and takes half
    of every batch; gradients are averaged with one all-reduce per optimizer step
  * data: C4 (web text) mixed with UltraChat conversations in the Gemma chat template (--chat_frac), streamed
  * the PLE table is memory-mapped straight from the downloaded safetensors file (shared by both processes)
  * resumable: full training state every --ckpt_minutes into OUT/ckpt/last.pt; `--resume auto` picks the newest
    last.pt found under /kaggle/input (attach the previous run's output) or OUT; LR schedule spans --total_tokens
  * stops by itself after --hours, saving first
"""
import argparse, copy, datetime, gc, glob, json, math, os, sys, time


def str2bool(v):
    return str(v).lower() in ("1", "true", "t", "yes", "y")


ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="LittleBit")
ap.add_argument("--model_id", default="google/gemma-4-E2B-it")
ap.add_argument("--mode", default="train", choices=["check", "train"])
ap.add_argument("--bits", type=float, default=0.1)
ap.add_argument("--seqlen", type=int, default=1024)
ap.add_argument("--batch", type=int, default=4, help="sequences per GPU per micro-step")
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--lr", type=float, default=8e-5)
ap.add_argument("--warmup_steps", type=int, default=100)
ap.add_argument("--total_tokens", type=float, default=150e6, help="length of the whole LR schedule (all sessions)")
ap.add_argument("--l2l", type=float, default=10.0)
ap.add_argument("--quant_func", default="SmoothSign")
ap.add_argument("--residual", type=str2bool, default=True)
ap.add_argument("--itq", type=str2bool, default=True)
ap.add_argument("--itq_iter", type=int, default=50)
ap.add_argument("--kv_factor", type=float, default=1.0)
ap.add_argument("--chat_frac", type=float, default=0.5, help="share of training tokens from UltraChat")
ap.add_argument("--eval_windows", type=int, default=8)
ap.add_argument("--eval_every", type=int, default=500, help="optimizer steps")
ap.add_argument("--log_every", type=int, default=25)
ap.add_argument("--ckpt_minutes", type=float, default=30)
ap.add_argument("--hours", type=float, default=11.0, help="save and stop after this much wall time")
ap.add_argument("--resume", default="auto", help="auto | none | path to last.pt")
ap.add_argument("--kd_chunk", type=int, default=256)
ap.add_argument("--gen_tokens", type=int, default=48)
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
import torch.distributed as dist
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import (Gemma4ForCausalLM, Gemma4TextRotaryEmbedding,
                                                        Gemma4TextScaledWordEmbedding)
from quantization.utils.quant_util import apply_littlebit_patch
from quantization.modules import LittleBitLinear


def fused_forward(self, x):
    """official LittleBitLinear.forward with the scales folded into the sign matrices (verified equal, smoke v3)"""
    shp = x.shape
    with torch.autocast(x.device.type, enabled=False):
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

# ----------------------------------------------------------------------------------------- processes / devices
CUDA = torch.cuda.is_available() and not args.tiny
WORLD = int(os.environ.get("WORLD_SIZE", "1"))
DIST = WORLD > 1 and args.mode == "train"
if DIST:
    dist.init_process_group("nccl" if CUDA else "gloo", timeout=datetime.timedelta(minutes=60))
RANK = dist.get_rank() if DIST else 0
LRANK = int(os.environ.get("LOCAL_RANK", "0"))
DEV = torch.device(f"cuda:{LRANK}") if CUDA else torch.device("cpu")
if CUDA:
    torch.cuda.set_device(DEV)
    os.environ["LOCAL_RANK"] = str(LRANK)               # official init runs its SVDs on cuda:LOCAL_RANK
MAIN = RANK == 0
torch.manual_seed(args.seed)
os.makedirs(args.out, exist_ok=True)
LOG = open(os.path.join(args.out, "log.txt"), "a", encoding="utf-8") if MAIN else None


def log(*a, all_ranks=False):
    s = " ".join(str(x) for x in a)
    if MAIN or all_ranks:
        s = (f"[rank {RANK}] " if all_ranks and DIST else "") + s
        print(s, flush=True)
        if LOG: LOG.write(s + "\n"); LOG.flush()


def gb():
    return round(torch.cuda.max_memory_allocated(DEV) / 2**30, 2) if CUDA else 0.0


def barrier():
    if DIST: dist.barrier()


# ----------------------------------------------------------------------------------------- weights
def tiny_config():
    return Gemma4TextConfig(
        vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=5, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, global_head_dim=32, hidden_size_per_layer_input=8,
        vocab_size_per_layer_input=512, num_kv_shared_layers=2, use_double_wide_mlp=True, sliding_window=16,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "sliding_attention", "full_attention"],
        final_logit_softcapping=30.0, hidden_activation="gelu_pytorch_tanh", bos_token_id=2, eos_token_id=1)


PLE_KEY = "model.language_model.embed_tokens_per_layer.weight"


def ple_memmap(path):
    """the 262144 x 8960 bf16 PLE table, memory-mapped from the safetensors file (no copy; page cache is shared)"""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(n))
    info = hdr[PLE_KEY]
    assert info["dtype"] == "BF16", info["dtype"]
    s, _ = info["data_offsets"]
    return np.memmap(path, dtype=np.int16, mode="r", offset=8 + n + s, shape=tuple(info["shape"]))


def load_source():
    """-> text config, text state dict (CPU), PLE table (tensor or memmap), tokenizer, stock tiny model, path"""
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
        return cfg, sd, ref.model.embed_tokens_per_layer.weight.detach().clone(), None, ref, None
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
    return cfg, sd, ple_memmap(path), AutoTokenizer.from_pretrained(args.model_id), None, path


def build(cfg, sd, dtype, device):
    """Gemma4ForCausalLM without the PLE table (vocab 1 placeholder), weights from sd, on `device`."""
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
    return m.to(device)


class PLE:
    """per-layer embedding lookup on the CPU: table[ids] * sqrt(256) -> (B, T, layers, 256) float32"""
    def __init__(self, table, cfg):
        self.t, self.L, self.d = table, cfg.num_hidden_layers, cfg.hidden_size_per_layer_input
        self.scale = float(self.d) ** 0.5

    def __call__(self, ids):
        ids = ids.cpu()
        if isinstance(self.t, np.memmap):
            rows = torch.from_numpy(np.ascontiguousarray(self.t[ids.reshape(-1).numpy()])).view(torch.bfloat16)
        else:
            rows = self.t[ids.reshape(-1)]
        return (rows.float() * self.scale).view(*ids.shape, self.L, self.d)


def body(model, ids, ple_x, hidden=False, emb_dtype=None):
    dev = model.model.embed_tokens.weight.device
    ids = ids.to(dev)
    emb = model.model.embed_tokens(ids)
    dt = emb_dtype or emb.dtype
    return model.model(inputs_embeds=emb.to(dt), per_layer_inputs=ple_x.to(dev, dt), output_hidden_states=hidden,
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
    of tokens at its target fraction. State = documents/tokens consumed per source (the partly used buffer is dropped
    on resume). Every rank runs an identical Mixer and keeps its own slice of every global batch."""
    def __init__(self, sources, state=None):
        self.src = sources                                       # name -> (doc generator factory, fraction)
        self.state = copy.deepcopy(state) if state else {n: dict(docs=0, tokens=0, epochs=0) for n in sources}
        self.it = {n: self.src[n][0](self.state[n]["docs"]) for n in sources}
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
                log(f"data: source {n} error {type(e).__name__}: {str(e)[:100]} - retry in {w}s", all_ranks=True)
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
            n = min(self.src, key=lambda k: self.state[k]["tokens"] / self.src[k][1])
            self.buf.extend(self._doc(n))
        k = L if self.buf[0] == BOS else L - 1                  # a document starts here: no double <bos>
        w = ([] if k == L else [BOS]) + self.buf[:k]; del self.buf[:k]
        return w

    def batch(self, n_local, L):
        """this rank's n_local windows out of the next WORLD * n_local"""
        ws = [self.window(L) for _ in range(WORLD * n_local)]
        return torch.tensor(ws[RANK * n_local: (RANK + 1) * n_local], dtype=torch.long)


def eval_sets():
    """fixed eval windows: WikiText-2 test (same as the smoke test) and held-out UltraChat test conversations"""
    if args.tiny:
        m = Mixer({"toy": (lambda s: toy_docs(s, "test"), 1.0)})
        w = torch.tensor([m.window(128) for _ in range(args.eval_windows)])
        return {"toy": w}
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
def ppl(model, windows, autocast=False):
    was = model.training; model.eval()
    E, cap = model.lm_head.weight, model.config.final_logit_softcapping
    nll, n = 0.0, 0
    for w in windows:
        w = w[None]
        with torch.autocast("cuda", torch.float16, enabled=autocast and CUDA):
            h = body(model, w, PLE_(w), emb_dtype=torch.float32 if autocast else None).last_hidden_state[0]
        tgt = w[0, 1:].to(h.device)
        for i in range(0, h.shape[0] - 1, args.kd_chunk):
            z = head(h[i:min(i + args.kd_chunk, h.shape[0] - 1)], E, cap)
            nll += F.cross_entropy(z, tgt[i:i + z.shape[0]], reduction="sum").item(); n += z.shape[0]
    model.train(was)
    return math.exp(nll / n) if nll == nll else float("nan")


@torch.no_grad()
def sample(model, n, autocast=False):
    was = model.training; model.eval()
    ids = PROMPT.clone()
    E, cap = model.lm_head.weight, model.config.final_logit_softcapping
    for _ in range(n):
        with torch.autocast("cuda", torch.float16, enabled=autocast and CUDA):
            h = body(model, ids[None], PLE_(ids[None]), emb_dtype=torch.float32 if autocast else None).last_hidden_state[0, -1:]
        nxt = head(h, E, cap).argmax(-1).cpu()
        ids = torch.cat([ids, nxt])
        if nxt.item() in EOS_IDS:
            break
    model.train(was)
    out = ids[PROMPT.numel():]
    return TOK.decode(out) if TOK is not None else str(out.tolist())


def evaluate(model, autocast):
    return {k: round(ppl(model, w, autocast), 3) for k, w in EVALS.items()}


# ----------------------------------------------------------------------------------------- student
def make_student():
    t0 = time.time()
    m = build(CFG, SD, torch.float32, torch.device("cpu"))
    m.model.embed_tokens.half()
    for n, p in m.named_parameters():
        if "lm_head" in n or "embed" in n:
            p.requires_grad = False
    qa = argparse.Namespace(quant_func=args.quant_func, quant_mod="LittleBitLinear", residual=args.residual,
                            split_dim=1024, eff_bit=args.bits, min_split_dim=8, use_itq=args.itq,
                            itq_n_iter=args.itq_iter, kv_factor=args.kv_factor, model_id=args.model_id)
    m = apply_littlebit_patch(m, qa, do_train=True).to(DEV)
    lbs = [x for x in m.modules() if isinstance(x, LittleBitLinear)]
    nbit = sum(x.total_bit_usage for x in lbs); npar = sum(x.in_features * x.out_features for x in lbs)
    ntrain = sum(p.numel() for p in m.parameters() if p.requires_grad)
    log(f"[{args.bits} BPW] LittleBit layers {len(lbs)} | weights {npar / 1e9:.3f}B -> {nbit / 8 / 2**20:.1f} MB "
        f"({nbit / npar:.4f} bits/weight) | trainable {ntrain / 1e6:.0f}M | init {time.time() - t0:.0f}s", all_ranks=True)
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.config.use_cache = False
    return m, dict(lb_layers=len(lbs), weights=npar, bits_per_weight=nbit / npar, lb_mb=nbit / 8 / 2**20)


class HeadKD(torch.autograd.Function):
    """sum over tokens of KL(teacher || student) through the soft-capped tied head, chunked; gradient formed in
    forward (verified against autograd in the smoke test)"""
    @staticmethod
    def forward(ctx, hs, ht, E, cap, chunk):
        tot = torch.zeros((), device=hs.device, dtype=torch.float32)
        g = torch.empty_like(hs)
        for i in range(0, hs.shape[0], chunk):
            zs = (hs[i:i + chunk].to(E.dtype) @ E.t()).float()
            zt = (ht[i:i + chunk].to(E.dtype) @ E.t()).float()
            ts = torch.tanh(zs / cap) if cap else None
            ls = F.log_softmax(ts * cap if cap else zs, -1); del zs
            lt = F.log_softmax(torch.tanh(zt / cap) * cap if cap else zt, -1); del zt
            pt = lt.exp()
            tot += (pt * (lt - ls)).sum()
            dz = ls.exp().sub_(pt)
            if cap:
                dz.mul_(1 - ts * ts)
            g[i:i + chunk] = (dz.to(E.dtype) @ E).to(g.dtype)
            del ls, lt, pt, dz, ts
        ctx.save_for_backward(g)
        return tot

    @staticmethod
    def backward(ctx, go):
        g, = ctx.saved_tensors
        return g * go.to(g.dtype), None, None, None, None


def export(student, info, step, tokens):
    """packed inference checkpoint (signs packed by the official state_dict, scales bf16), ~26 MB at 0.1"""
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
            s = json.load(open(os.path.join(os.path.dirname(c), "meta.json")))["step"]
        except Exception:
            s = 0
        if s > best_step:
            best, best_step = c, s
    return best


# ----------------------------------------------------------------------------------------- main: shared setup
if CUDA and MAIN:
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i); log(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.1f} GB")
CFG, SD, PLE_T, TOK, REF, SRC_PATH = load_source()
PLE_ = PLE(PLE_T, CFG)
BOS = CFG.bos_token_id if TOK is None else TOK.bos_token_id
log(f"source loaded in {time.time() - T_START:.0f}s | decoder "
    f"{sum(v.numel() for k, v in SD.items() if 'embed' not in k) / 1e9:.3f}B | PLE table {tuple(PLE_T.shape)} "
    f"({'memory-mapped' if isinstance(PLE_T, np.memmap) else 'in RAM'})")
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
EVALS = eval_sets() if MAIN else {}

# ----------------------------------------------------------------------------------------- mode: check
if args.mode == "check":
    """is our teacher the real Gemma 4? our loader + external PLE vs the stock HF model, on identical windows"""
    ours = build(CFG, SD, torch.float32 if args.tiny else torch.float16, DEV).eval()
    if args.tiny:
        stock, sdev = REF, DEV
    else:
        sdev = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
        from transformers import AutoModelForImageTextToText
        t0 = time.time()
        stock = AutoModelForImageTextToText.from_pretrained(args.model_id, dtype=torch.float16, device_map={"": sdev}).eval()
        log(f"stock model {type(stock).__name__} loaded in {time.time() - t0:.0f}s on {sdev}")
    wins = torch.cat([w[:, :512] for w in EVALS.values()])
    E, cap = ours.lm_head.weight, CFG.final_logit_softcapping
    nll_o = nll_s = 0.0; n = 0; agree = 0; maxd = 0.0
    with torch.no_grad():
        for w in wins:
            w = w[None]
            zs = stock(input_ids=w.to(sdev)).logits[0, :-1].float().to(DEV)
            h = body(ours, w, PLE_(w)).last_hidden_state[0, :-1]
            zo = torch.cat([head(h[i:i + 128], E, cap) for i in range(0, h.shape[0], 128)])
            tgt = w[0, 1:].to(DEV)
            nll_s += F.cross_entropy(zs, tgt, reduction="sum").item(); nll_o += F.cross_entropy(zo, tgt, reduction="sum").item()
            agree += (zs.argmax(-1) == zo.argmax(-1)).sum().item(); n += tgt.numel()
            maxd = max(maxd, (zs - zo).abs().max().item())
            del zs, zo, h
    ps, po = math.exp(nll_s / n), math.exp(nll_o / n)
    log(f"TEACHER CHECK on {wins.shape[0]} windows x 512 ({', '.join(EVALS)}): stock PPL {ps:.3f} | ours PPL {po:.3f} | "
        f"same top-1 token {agree / n * 100:.2f}% | max |logit diff| {maxd:.3f}")
    ok = abs(po / ps - 1) < 0.01 and agree / n > 0.98
    log("TEACHER CHECK:", "OK - our loader matches the stock model" if ok else "MISMATCH - do not train until fixed")
    json.dump(dict(stock_ppl=ps, ours_ppl=po, top1_agree=agree / n, max_logit_diff=maxd, ok=ok),
              open(os.path.join(args.out, "teacher_check.json"), "w"), indent=2)
    sys.exit(0 if ok else 1)

# ----------------------------------------------------------------------------------------- mode: train
teacher = build(CFG, SD, torch.float32 if args.tiny else torch.float16, DEV).eval()
for p in teacher.parameters():
    p.requires_grad = False
# build the students one process at a time (each needs ~8 GB of CPU RAM for its fp32 copy during init)
student = info = None
for r in range(WORLD if DIST else 1):
    if r == RANK:
        student, info = make_student()
    gc.collect(); barrier()
del SD; gc.collect()
params = [p for p in student.parameters() if p.requires_grad]
pnames = [n for n, p in student.named_parameters() if p.requires_grad]
if DIST:                                          # identical start on every GPU (the ITQ init is random)
    with torch.no_grad():
        for t in list(student.parameters()) + list(student.buffers()):
            dist.broadcast(t.data, 0)

tok_per_step = WORLD * args.batch * args.accum * args.seqlen
TOTAL_STEPS = max(1, int(args.total_tokens // tok_per_step))
opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
wu = min(args.warmup_steps, max(1, TOTAL_STEPS // 10))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / wu if s < wu else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - wu) / max(1, TOTAL_STEPS - wu)))))
scaler = torch.amp.GradScaler("cuda", init_scale=1.0, enabled=CUDA)

src = {"toy": (toy_docs, 1.0)} if args.tiny else {"c4": (c4_docs, 1 - args.chat_frac), "chat": (chat_docs, args.chat_frac)}
src = {k: v for k, v in src.items() if v[1] > 0}
step, tokens, hist, data_state = 0, 0, [], None
rp = find_resume()
if rp:
    ck = torch.load(rp, map_location="cpu", weights_only=True)
    assert ck["pnames"] == pnames and ck["bits"] == args.bits, "checkpoint is for a different model / bit width"
    with torch.no_grad():
        for p, v in zip(params, ck["params"]):
            p.copy_(v)
    opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
    step, tokens, hist, data_state = ck["step"], ck["tokens"], ck["hist"], ck["data"]
    log(f"RESUMED from {rp}: step {step}, {tokens:,} tokens so far, data {data_state}")
    del ck; gc.collect()
else:
    log("starting from the LittleBit-2 initialization (no checkpoint found)")
data = Mixer(src, data_state)
if MAIN and TOK is not None and step == 0:                  # show what the training text looks like
    _m = Mixer(src)
    for _ in range(3):
        log("data sample: " + repr(TOK.decode(_m.window(args.seqlen)[:120]))[:400])
    log(f"data sample mix: {_m.state}")
    del _m
log(f"plan: {WORLD} GPU(s) x batch {args.batch} x accum {args.accum} x {args.seqlen} = {tok_per_step:,} tokens/step | "
    f"schedule {TOTAL_STEPS:,} steps = {args.total_tokens / 1e6:.0f}M tokens | lr {args.lr} | chat share {args.chat_frac}")

if MAIN:
    if step == 0:
        log(f"teacher PPL: {evaluate(teacher, False)} | sample: {sample(teacher, args.gen_tokens)!r}")
    log(f"student PPL at step {step}: {evaluate(student, True)}")
barrier()


def save_ckpt():
    if DIST:                                      # the GPUs must hold identical students
        c = torch.stack([sum(p.double().sum() for p in params), sum(p.double().abs().sum() for p in params)])
        c0 = c.clone(); dist.broadcast(c0, 0)
        if not torch.allclose(c, c0, rtol=1e-9):
            log(f"WARNING: student on rank {RANK} drifted from rank 0: {c.tolist()} vs {c0.tolist()}", all_ranks=True)
    if not MAIN:
        return
    d = os.path.join(args.out, "ckpt"); os.makedirs(d, exist_ok=True)
    t0 = time.time()
    torch.save(dict(params=[p.detach().cpu() for p in params], pnames=pnames, bits=args.bits, opt=opt.state_dict(),
                    sched=sched.state_dict(), scaler=scaler.state_dict(), step=step, tokens=tokens, hist=hist,
                    data=data.state, args=vars(args)), os.path.join(d, "tmp.pt"))
    os.replace(os.path.join(d, "tmp.pt"), os.path.join(d, "last.pt"))
    json.dump(dict(step=step, tokens=tokens, data=data.state, total_steps=TOTAL_STEPS), open(os.path.join(d, "meta.json"), "w"))
    export(student, info, step, tokens)
    log(f"checkpoint saved at step {step} ({tokens / 1e6:.1f}M tokens) in {time.time() - t0:.0f}s")


E, cap = student.lm_head.weight, student.config.final_logit_softcapping
teacher.eval(); student.train()
t_sess, tok_sess, t_ck, t_log, tok_log = time.time(), 0, time.time(), time.time(), 0
run = dict(kd=0.0, l2l=0.0, gn=0.0, n=0)
stop = False
while step < TOTAL_STEPS and not stop:
    for _ in range(args.accum):
        x = data.batch(args.batch, args.seqlen); px = PLE_(x)
        with torch.no_grad():
            to = body(teacher, x, px, hidden=True)
            ht, hT = to.hidden_states[1:], to.last_hidden_state
            del to
        with torch.autocast("cuda", torch.float16, enabled=CUDA):
            so = body(student, x, px, hidden=True, emb_dtype=torch.float32)
        hs, hS = so.hidden_states[1:], so.last_hidden_state
        l2l = sum(F.mse_loss(a.float(), b.float()) for a, b in zip(hs, ht)) * args.l2l
        kd = HeadKD.apply(hS.reshape(-1, hS.shape[-1]), hT.reshape(-1, hT.shape[-1]).to(hS.dtype), E, cap,
                          args.kd_chunk) / x.shape[0]
        scaler.scale((kd + l2l) / args.accum).backward()
        run["kd"] += kd.item() / args.accum; run["l2l"] += l2l.item() / args.accum
        tok_sess += x.numel() * WORLD
        del so, hs, hS, ht, hT, kd, l2l
    if DIST:                                      # average gradients over GPUs: one flat all-reduce
        gs = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
        flat = torch.cat([g.reshape(-1) for g in gs]); dist.all_reduce(flat); flat.div_(WORLD)
        o = 0
        for p, g in zip(params, gs):
            p.grad = flat[o:o + g.numel()].view_as(g).clone() if p.grad is None else p.grad.copy_(flat[o:o + g.numel()].view_as(g))
            o += g.numel()
        del flat, gs
    scaler.unscale_(opt)
    gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
    scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
    step += 1; tokens += tok_per_step
    run["gn"] += gn; run["n"] += 1
    if step % args.log_every == 0 or step == 1:
        el = time.time() - t_sess; k = run["n"]
        rec = dict(step=step, tokens=tokens, kd=run["kd"] / k, l2l=run["l2l"] / k, gn=run["gn"] / k, lr=sched.get_last_lr()[0])
        hist.append(rec)
        log(f"step {step}/{TOTAL_STEPS} | {tokens / 1e6:.2f}M tok | kd {rec['kd']:.1f} l2l {rec['l2l']:.1f} gnorm {rec['gn']:.0f} "
            f"lr {rec['lr']:.2e} | {(tok_sess - tok_log) / (time.time() - t_log):.0f} tok/s | GPU mem {gb()} GB | "
            f"session {el / 3600:.2f} h")
        run = dict(kd=0.0, l2l=0.0, gn=0.0, n=0); t_log, tok_log = time.time(), tok_sess
    if MAIN and step % args.eval_every == 0:
        t0 = time.time()
        r = evaluate(student, True); s = sample(student, args.gen_tokens, True)
        hist.append(dict(step=step, tokens=tokens, eval=r, sample=s))
        log(f"EVAL step {step} ({tokens / 1e6:.1f}M tokens): PPL {r} | sample {s!r} ({time.time() - t0:.0f}s)")
    over = time.time() - T_START > args.hours * 3600
    due = time.time() - t_ck > args.ckpt_minutes * 60
    if DIST:                                      # both decisions must be the same on every GPU
        f = torch.tensor([float(over), float(due)], device=DEV); dist.all_reduce(f, op=dist.ReduceOp.MAX)
        over, due = f[0].item() > 0, f[1].item() > 0
    stop = over
    if stop or due:
        save_ckpt(); t_ck = time.time()

if not stop:
    save_ckpt()
if MAIN:
    r = evaluate(student, True); s = sample(student, args.gen_tokens, True)
    log(f"\n================ SESSION END ================\nstep {step}/{TOTAL_STEPS} | {tokens / 1e6:.1f}M tokens total "
        f"({tok_sess / 1e6:.1f}M this session at {tok_sess / (time.time() - t_sess):.0f} tok/s)\nPPL {r}\nsample {s!r}\n"
        + ("schedule finished" if step >= TOTAL_STEPS else
           "not finished: attach this run's output as input to the next session; it resumes automatically"))
    json.dump(dict(step=step, tokens=tokens, final_eval=r, sample=s, hist=hist), open(os.path.join(args.out, "results.json"), "w"), indent=1)
barrier()
if DIST:
    dist.destroy_process_group()
