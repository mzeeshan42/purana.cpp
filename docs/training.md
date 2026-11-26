# Training LittleBit models

Purana only runs models. Compression happens in [`training/`](../training) with the official
[LittleBit code](https://github.com/SamsungLabs/LittleBit) (pinned commit `0ceadcf`) on free Kaggle accelerators.

## Recipe (Gemma 4 E2B-it)

- **Student:** the text decoder with every linear layer replaced by `LittleBitLinear`. It uses the LittleBit-2 Joint-ITQ initialization, a residual path, and SmoothSign gradients. Embeddings, the tied head and the per-layer embedding table stay frozen.
- **Teacher:** the original model.
- **Loss:** KL divergence of the soft-capped output distributions, plus 10 × the per-layer hidden-state MSE.
- **Optimizer:** AdamW, lr 8e-5 to 1e-4, warmup then a cosine schedule over the whole multi-session token budget.
- **Data:** C4 web text mixed with UltraChat conversations in the Gemma chat template, streamed. The chat share is `--chat_frac`, and shares are counted from the start of each session.
- **Evaluation:** WikiText-2 test perplexity, held-out UltraChat perplexity, and a greedy chat sample.

## Scripts

| File | Hardware | Notes |
|---|---|---|
| `gemma_lb_train.py` | Kaggle 2× T4 | data parallel with `torchrun`, fp16 autocast, ~1,000 tok/s at 0.1 bpw |
| `gemma_lb_tpu.py` | Kaggle TPU v5e-8 | single-process XLA SPMD over 8 chips, FSDP-style sharding, bf16; also runs on CPU (`--tiny`) |
| `build_gemma_train_notebook.py`, `build_gemma_tpu_notebook.py` | | embed the script into a Kaggle notebook and write `push/<slug>/` |

## Sessions

Kaggle sessions are limited to about 12 h on GPU and 9 h on TPU, so each script saves its full state (`ckpt/last.pt`) every
30–45 minutes and stops on its own before the limit.

To continue, push a new notebook whose `kernel_sources` lists the previous session. The script finds the newest
`last.pt` under `/kaggle/input` and resumes the schedule and the data stream where they stopped:

```powershell
python training\build_gemma_tpu_notebook.py gemma-lb-tpu-s2 gemma-lb-tpu
```

```powershell
kaggle kernels push -p training\push\gemma-lb-tpu-s2 --accelerator TpuV5E8
```

Each session also writes a small inference checkpoint (`gemma4_e2b_lb<bits>/`, ~27 MB at 0.1 bpw). Download it with
`--file-pattern` to skip the large training state, then convert it with `tools/export_gemma4.py`.
