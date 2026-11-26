"""
littlebit_t4_train.py - run the OFFICIAL LittleBit QAT (github.com/SamsungLabs/LittleBit) on NVIDIA T4s.

Algorithm code is imported unchanged from the official repo:
  apply_littlebit_patch (LittleBitLinear, Dual-SVID, residual), KDTrainer (KL + l2l MSE loss),
  prepare_dataset (WikiText-2 / C4 2048-token blocks), prepare_model_for_training (frozen embed/head).
Only the plumbing differs from main.py, because T4 (sm_75) has no bfloat16:
  * student kept in fp32 and trained with fp16 autocast (HF Trainer fp16=True) instead of bf16
  * teacher loaded in fp16 directly on the GPU instead of DeepSpeed ZeRO-3 bf16 with CPU offload
  * KDTrainer.mse_loss computed in fp32 instead of a bf16 autocast block
  * no wandb / GPUtil / mpi4py; optional --max_steps
Checkpoints are saved exactly like main.py's save_artifacts (packed signs, bf16 scales, littlebit_config.json).

single GPU : python littlebit_t4_train.py --repo LittleBit --model_id facebook/opt-125m ...
two GPUs   : torchrun --nproc_per_node 2 littlebit_t4_train.py ...
"""
import argparse, json, os, sys, time


def str2bool(v):
    return str(v).lower() in ("1", "true", "t", "yes", "y")


ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="LittleBit")
ap.add_argument("--model_id", default="facebook/opt-125m")
ap.add_argument("--data_root", default="./data")
ap.add_argument("--dataset", default="wikitext2", choices=["c4", "wikitext2", "c4_wiki"])
ap.add_argument("--save_dir", default="outputs/run")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--num_train_epochs", type=float, default=1.0)
ap.add_argument("--max_steps", type=int, default=-1)
ap.add_argument("--per_device_train_batch_size", type=int, default=4)
ap.add_argument("--gradient_accumulation_steps", type=int, default=1)
ap.add_argument("--warmup_ratio", type=float, default=0.02)
ap.add_argument("--lr", type=float, default=8e-5)
ap.add_argument("--l2l_loss_scale", type=float, default=10.0)
ap.add_argument("--quant_func", default="SmoothSign")
ap.add_argument("--quant_mod", default="LittleBitLinear")
ap.add_argument("--residual", type=str2bool, default=True)
ap.add_argument("--split_dim", type=int, default=1024)
ap.add_argument("--eff_bit", type=float, default=1.0)
ap.add_argument("--kv_factor", type=float, default=1.0)
ap.add_argument("--min_split_dim", type=int, default=8)
ap.add_argument("--use_itq", type=str2bool, default=False)
ap.add_argument("--itq_n_iter", type=int, default=50)
ap.add_argument("--prepare_only", type=str2bool, default=False,
                help="tokenize + cache the dataset and exit (run once with plain python before torchrun, "
                     "so the two GPU processes don't both build and write the same cache)")
args = ap.parse_args()

sys.path.insert(0, os.path.abspath(args.repo))
import torch
import torch.nn.functional as F
import datasets as hf_datasets
from transformers import AutoModelForCausalLM, TrainingArguments, default_data_collator, set_seed

import utils.datautils as datautils
from quantization.utils.quant_util import apply_littlebit_patch
from utils.datautils import prepare_dataset, load_tokenizer
from utils.kd_utils import KDTrainer
from utils.utils import prepare_model_for_training, print_trainable_parameters

# 'wikitext' moved to 'Salesforce/wikitext' on the Hub; fall back if the short name fails.
_orig_load = datautils.load_dataset
def _load_dataset(name, *a, **k):
    try:
        return _orig_load(name, *a, **k)
    except Exception:
        if name == "wikitext":
            return _orig_load("Salesforce/wikitext", *a, **k)
        raise
datautils.load_dataset = _load_dataset

# T4: no bf16 -> the l2l MSE in fp32 (official code wraps it in a bf16 autocast)
KDTrainer.mse_loss = lambda self, s, t: F.mse_loss(s.float(), t.float())


class ChunkedKD(torch.autograd.Function):
    """Same value and gradient as the official ce_loss:
         F.kl_div(log_softmax(s), softmax(t), reduction='batchmean')  = sum p_t (log p_t - log p_s) / B
         d/ds = (softmax(s) - softmax(t)) / B
    but computed CHUNK rows at a time, so no full (B,T,V) fp32 temporaries are kept (OPT vocab = 50272:
    one fp32 copy of 4x2048 logits is 1.6 GB, the official version holds several)."""
    CHUNK = 1024

    @staticmethod
    def forward(ctx, s, t):
        B = s.shape[0]
        s2, t2 = s.reshape(-1, s.shape[-1]), t.reshape(-1, t.shape[-1])
        total = torch.zeros((), device=s.device, dtype=torch.float32)
        for i in range(0, s2.shape[0], ChunkedKD.CHUNK):
            ls, lt = F.log_softmax(s2[i:i + ChunkedKD.CHUNK].float(), -1), F.log_softmax(t2[i:i + ChunkedKD.CHUNK].float(), -1)
            total += (lt.exp() * (lt - ls)).sum()
        ctx.save_for_backward(s, t); ctx.B = B
        return total / B

    @staticmethod
    def backward(ctx, go):
        s, t = ctx.saved_tensors
        s2, t2 = s.reshape(-1, s.shape[-1]), t.reshape(-1, t.shape[-1])
        g = torch.empty_like(s2)
        for i in range(0, s2.shape[0], ChunkedKD.CHUNK):
            d = F.softmax(s2[i:i + ChunkedKD.CHUNK].float(), -1) - F.softmax(t2[i:i + ChunkedKD.CHUNK].float(), -1)
            g[i:i + ChunkedKD.CHUNK] = (d * (go / ctx.B)).to(g.dtype)
        return g.view_as(s), None


KDTrainer.ce_loss = lambda self, s, t: ChunkedKD.apply(s, t.detach())

set_seed(args.seed)
tokenizer = load_tokenizer(args.model_id)
if args.prepare_only:
    ds = prepare_dataset(args, tokenizer)
    print(f"dataset {args.dataset}: {len(ds)} blocks of 2048 = {len(ds) * 2048:,} tokens")
    sys.exit(0)

local_rank = int(os.environ.get("LOCAL_RANK", "0"))
device = torch.device(f"cuda:{local_rank}")
torch.cuda.set_device(device)
is_main = local_rank == 0
os.makedirs(args.save_dir, exist_ok=True)
train_set = prepare_dataset(args, tokenizer)
if is_main:
    print(f"train set: {len(train_set)} blocks of 2048 tokens | world size {os.environ.get('WORLD_SIZE', '1')}")

t0 = time.time()
student = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.float32, low_cpu_mem_usage=True)
student.config.use_cache = False
prepare_model_for_training(student)
student = apply_littlebit_patch(student, args, do_train=True)
student.to(device)
if is_main:
    print_trainable_parameters(student)
    lbs = [m for m in student.modules() if type(m).__name__ == "LittleBitLinear"]
    bits = sum(m.total_bit_usage for m in lbs); n = sum(m.in_features * m.out_features for m in lbs)
    print(f"LittleBit layers: {len(lbs)} | effective bits {bits / n:.4f} (target {args.eff_bit}) | init {time.time() - t0:.0f}s")

teacher = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.float16).to(device).eval()
teacher.config.use_cache = False
for p in teacher.parameters():
    p.requires_grad = False

targs = TrainingArguments(
    output_dir=args.save_dir, per_device_train_batch_size=args.per_device_train_batch_size,
    gradient_accumulation_steps=args.gradient_accumulation_steps, warmup_ratio=args.warmup_ratio,
    num_train_epochs=args.num_train_epochs, max_steps=args.max_steps, learning_rate=args.lr,
    lr_scheduler_type="cosine", optim="adamw_torch", adam_beta1=0.9, adam_beta2=0.999,
    fp16=True, bf16=False, logging_steps=10, save_strategy="no", report_to="none", seed=args.seed,
    dataloader_num_workers=2, ddp_find_unused_parameters=False,
)
trainer = KDTrainer(model=student, teacher_model=teacher, l2l_loss_scale=args.l2l_loss_scale,
                    processing_class=tokenizer, train_dataset=train_set, args=targs,
                    data_collator=default_data_collator)
t1 = time.time()
trainer.train()
train_s = time.time() - t1

# ---------------- save exactly like main.py save_artifacts (non-DeepSpeed branch)
if trainer.is_world_process_zero():
    model = trainer.accelerator.unwrap_model(student) if hasattr(trainer, "accelerator") else student
    model.eval()
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    quant_params = {k: getattr(args, k) for k in ("quant_func", "eff_bit", "split_dim", "residual", "kv_factor",
                                                  "min_split_dim", "quant_mod", "use_itq", "itq_n_iter")}
    json.dump(quant_params, open(os.path.join(args.save_dir, "littlebit_config.json"), "w"), indent=2)
    for k, v in quant_params.items():
        setattr(model.config, k, v)
    model.config.use_cache = True
    for k, v in state.items():
        if "packed" not in k and "shape" not in k and v.dtype == torch.float32:
            state[k] = v.to(torch.bfloat16)
    model.save_pretrained(args.save_dir, state_dict=state, safe_serialization=True)
    tokenizer.save_pretrained(args.save_dir)
    steps = trainer.state.global_step
    world = int(os.environ.get("WORLD_SIZE", "1"))
    tokens = steps * args.per_device_train_batch_size * args.gradient_accumulation_steps * world * 2048
    info = dict(model_id=args.model_id, eff_bit=args.eff_bit, steps=steps, tokens=tokens,
                train_seconds=round(train_s), tokens_per_s=round(tokens / max(train_s, 1)), gpus=world,
                peak_gpu_gb=round(torch.cuda.max_memory_allocated(device) / 2**30, 2),
                final_loss=next((h["loss"] for h in reversed(trainer.state.log_history) if "loss" in h), None))
    json.dump(info, open(os.path.join(args.save_dir, "train_info.json"), "w"), indent=2)
    print(f"saved -> {args.save_dir} | {info}")
