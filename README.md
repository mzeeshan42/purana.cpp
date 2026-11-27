# Purana.cpp

**Run sub-1-bit LLMs on old GPUs and plain CPUs.** Purana is a single-file C++ inference engine for
[LittleBit](https://arxiv.org/abs/2506.13771)-compressed language models. It runs Gemma 4 E2B with its decoder squeezed
to **0.1 bits per weight** (1.8 B weights in 25 MB) on a 2 GB AMD RX 640 or a laptop CPU, at 35–40 tokens/s.

- **One file, no dependencies:** `src/purana.cpp` builds with a single `g++` command. OpenCL is loaded from the GPU driver at runtime, so there is no SDK, CUDA or ROCm.
- **Weights stay packed:** 32 signs per `uint`. The kernels add or subtract activations bit by bit and never rebuild a weight matrix.
- **GPU and CPU backends:** OpenCL for any GPU (tested on RX 640 / Polaris and Vega iGPU), and AVX2 + FMA + F16C for the CPU, with a spin-wait thread pool.
- **Verified against a PyTorch reference:** max logit difference 0.0075, same top-1 token at 100% of positions, and perplexity 826.32 vs 826.39.
- **Ready to chat:** built-in Gemma tokenizer and chat template, with streaming output and temperature, top-k and repetition-penalty sampling.

> Status: research project. The engine is solid; the 0.1 bpw Gemma model writes fluent, assistant-style text but does
> not answer questions reliably yet. A 0.3 bpw run on TPU is in progress (see [Roadmap](#roadmap)).

## Results

### Gemma 4 E2B-it, decoder at 0.1 bits per weight (LittleBit-2)

Trained by knowledge distillation from the original model on Kaggle (2× T4), in resumable ~11 h sessions:

| Training | Tokens | Chat perplexity ↓ | WikiText-2 perplexity ↓ |
|---|---|---|---|
| Original model (teacher, bf16) | – | 64 | 126 |
| Session 1 (50% chat data) | 41.9 M | 127.1 | 923 |
| Session 2 (50% chat data) | 81.9 M | 96.3 | 715 |
| Session 3 (80% chat data) | 120.9 M | **83.1** | **689** |

Chat perplexity is measured on held-out UltraChat conversations.

### Speed

Measured on 2026-11-27 with `--bench`, plus a 60-token sampled generation. The model file is 2.3 GB, the GPU buffers take 292 MB, and the output head is q4.

| Device | Context 128 | Context 1024 | Context 2048 | Generating |
|---|---|---|---|---|
| AMD RX 640 (2 GB, OpenCL) | 41 tok/s | 38 tok/s | 36 tok/s | 37 tok/s |
| AMD Vega 7 iGPU (Ryzen 5 5500U, OpenCL) | 38 tok/s | 36 tok/s | 35 tok/s | 34 tok/s |
| Ryzen 5 5500U, 6 threads (`--cpu`) | 38 tok/s | 33 tok/s | 31 tok/s | 36 tok/s |

All three backends produce the same text for the same seed. Over 700 positions, their logits differ by at most 0.002 and they pick the same top token at every position.

Where the time goes on the RX 640:
- The q4 output head (262k vocabulary × 1536) runs at about 84% of the card's measured 27 GB/s read bandwidth.
- Most of the rest is the fixed ~9 µs cost of each of the 636 kernel launches per token. A smaller vocabulary is the next big speed lever.

### Other models

| Model | Bits per weight | Notes |
|---|---|---|
| Qwen3-0.6B ([community checkpoint](https://huggingface.co/DaddyDevam/littlebit-qwen3-0.6b), official LittleBit format) | 0.62 | 32 MB of LittleBit weights. RX 640 (q4 head): **67 / 47 / 36 tok/s** at context 128 / 1024 / 2048. Matches the PyTorch reference to 3e-5 (`tools/export_qwen3.py`, `tools/qwen3_lb_ref.py`) |
| OPT-125m | ~1.0 | 10 MB of LittleBit weights; ~68 tok/s on the RX 640 in perplexity mode |
| Pythia-14M | 0.7 / 1.0 / 2.0 | phase-0 experiments ([`experiments/phase0`](experiments/phase0)) |
| TinyStories 2-bit (tiny) | 2.0 | runs on an **ESP32-C6** microcontroller at ~6 tok/s ([`experiments/esp32`](experiments/esp32)) |

## Quick start

**Requirements:**
- Windows 10/11 x64.
- A GPU with an OpenCL driver, or a CPU with AVX2 + FMA.
- MinGW-w64 `g++` (for example [MSYS2](https://www.msys2.org/): `pacman -S mingw-w64-ucrt-x86_64-gcc`).

**1. Build:**

```powershell
.\build.ps1
```

**2. Get the model.** The trained part is in this repo: [`release/gemma4-e2b-it-lb0.1`](release/gemma4-e2b-it-lb0.1), 27 MB. Everything else comes from the standard Gemma 4 E2B-it GGUF that you may already have, for example [unsloth/gemma-4-E2B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) `Q4_K_M`. The script combines the two and checks the result:

```powershell
pip install -r tools\requirements.txt
```

```powershell
python tools\make_model.py --gguf path\to\gemma-4-E2B-it-Q4_K_M.gguf
```

Use `--download` instead of `--gguf` to fetch the exact tested GGUF (3.1 GB). With that file, the script verifies that your model is bit-identical to the published build.

**3. Chat:** on the GPU, or with `--cpu` on the CPU.

```powershell
.\purana.exe models\gemma4-e2b-it-lb0.1.prna --chat --head q4
```

```powershell
.\purana.exe models\gemma4-e2b-it-lb0.1.prna --chat --cpu
```

To convert your own checkpoints, use `tools\export_gemma4.py CHECKPOINT_DIR GGUF OUT.prna`. For OPT checkpoints from the official LittleBit code, use `tools\export_official.py`.

## Usage

```
purana.exe MODEL.prna [options]
```

| Option | Meaning |
|---|---|
| `--chat` | Interactive chat (`/reset`, `/exit`) |
| `--prompt "text"` · `--n N` | Generate after a prompt. Gemma prompts are wrapped in the chat template unless `--raw` is given |
| `--cpu` · `--threads N` | CPU backend (default: number of physical cores) |
| `--device NAME` | Pick the OpenCL device by name substring (default `gfx804`) |
| `--head q4\|q8\|f16` | Format of the embedding / output head (q4 is fastest and within 0.3% of q8 in perplexity) |
| `--kv f16\|f32` | KV cache format (default f16) |
| `--temp T` · `--topk K` · `--rep R` · `--seed S` | Sampling settings (chat defaults: 0.7 / 40 / 1.15) |
| `--ppl IDS.npy` · `--windows N` · `--ctx N` | Perplexity over token windows (the official LittleBit protocol) |
| `--bench` · `--profile T` | Speed test; per-stage GPU timing at context T |
| `--tok-test IDS.npy` · `--dump-logits IDS.npy OUT.bin` | Tokenizer and numerics checks against the reference |

## How it works

A LittleBit layer replaces a weight matrix `W` with two sign matrices and three scale vectors:

```
y = h ⊙ (sign(U) · (l ⊙ (sign(V) · (g ⊙ x))))        (+ a second "residual" path of the same form)
```

`sign(U)` and `sign(V)` are stored as bits. At 0.1 bits per weight, the rank is so small that a 1536 × 12288 matrix (37 MB in fp16) becomes about 230 KB.

**GPU (OpenCL):**
- The rank stage reads packed sign words and adds or subtracts inputs, with the scales fused in.
- The output stage can also apply GeGLU, ReLU, the residual add, or the per-layer-embedding gate in the same kernel.
- Attention is split into 64-position chunks. All 8 query heads share one read of K and V (Gemma uses a single KV head), and the softmax runs in parallel.
- RMSNorm, residual and RoPE steps are fused, giving 636 kernel launches per token.

**CPU (AVX2):**
- Sign bits become float masks through a 256-entry XOR table, so `x ^ mask` flips signs 8 lanes at a time.
- Outputs are computed 8 at a time with transposed horizontal sums.
- KV cache is fp16, and threads wait in a fork-join spin-wait pool.

**Memory:**
- The 2.3 GB model file is memory-mapped.
- The per-layer-embedding table (2.35 B values, Q5_K) never leaves the file. Purana decodes one row per token on the CPU.
- The tied embedding / output head is quantized to q8 or q4 at load time.

The file format is documented in [docs/prna-format.md](docs/prna-format.md), and the training setup in [docs/training.md](docs/training.md).

## Repository layout

```
src/purana.cpp        the engine (GPU + CPU backends, tokenizers, chat)
build.ps1             build script
release/              published LittleBit checkpoints (the trained part only) + checksums
tools/                exporters (.prna writer, Gemma 4 / official LittleBit), PyTorch reference runners
training/             LittleBit-2 QAT scripts and Kaggle notebooks (2x T4 and TPU v5e-8), session push folders
tests/                export round-trip and LittleBit core tests
experiments/          phase0 (Pythia-14M), esp32 (microcontroller port), ncm_char, bnn_rl
docs/                 file format, training notes
```

Model files (`models/`), datasets (`data/`) and Kaggle run outputs (`training/runs/`) are not tracked.

## Roadmap

- **Gemma 4 E2B at 0.3 bits per weight.** It's being trained on a Kaggle TPU v5e-8 with the same pipeline, at roughly the same file size (~2.34 GB), with much better answers expected.
- **A smaller vocabulary and compressed embeddings.** The 262k-token head and the per-layer table dominate both file size and per-token time.
- **Batched prompt reading and parallel chats.** A prototype on the RX 640 measured 6.6× cheaper LittleBit layers per token at batch 16.
- **Linux build.** The only Windows-specific parts are file mapping and the OpenCL loader.
- **Research:** per-expert LittleBit for mixture-of-experts models, and structure-first generation (see [`experiments/ncm_char`](experiments/ncm_char)).

## Acknowledgements

- **LittleBit:** *LittleBit: Ultra Low-Bit Quantization via Latent Factorization* ([arXiv 2506.13771](https://arxiv.org/abs/2506.13771)), and LittleBit-2 ([arXiv 2603.00042](https://arxiv.org/abs/2603.00042)). The official code at [SamsungLabs/LittleBit](https://github.com/SamsungLabs/LittleBit) is used for training and initialization.
- **Gemma 4** by Google (Apache 2.0). Purana reads the tokenizer and embedding tables from a Gemma GGUF.
- The GGUF format and the general spirit come from [llama.cpp](https://github.com/ggml-org/llama.cpp).

## License

[MIT](LICENSE). Model weights are not included; models derived from Gemma follow Gemma's license.
