# Gemma 4 E2B-it, LittleBit-2 at 0.1 bits per weight

The text decoder of [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it), compressed with LittleBit-2:
1.88 B weights in 276 LittleBit layers, stored in **21.3 MB** (0.095 bits per weight).

This folder holds only the trained part. The tokenizer, the token embedding / output head and the per-layer embedding
table are unchanged from the original model, so [`tools/make_model.py`](../../tools/make_model.py) takes them from a standard
Gemma 4 E2B-it GGUF:

```powershell
pip install -r tools\requirements.txt
```

```powershell
python tools\make_model.py --gguf path\to\gemma-4-E2B-it-Q4_K_M.gguf
```

```powershell
.\purana.exe models\gemma4-e2b-it-lb0.1.prna --chat --head q4
```

With the tested GGUF ([unsloth/gemma-4-E2B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF), revision
`f064409`, or `--download` to fetch exactly that file), the script checks that your `.prna` is bit-identical to the
published build. All checksums are listed in `SHA256SUMS`.

## Training

- **Method:** knowledge distillation from the original model. The loss is KL divergence through the soft-capped head plus 10 × the per-layer hidden-state MSE, with LittleBit-2 Joint-ITQ initialization, a residual path and SmoothSign gradients.
- **Data:** 120.9 M tokens of C4 and UltraChat, 50% chat for the first 81.9 M tokens and 80% after that. Training ran in three ~11 h sessions on Kaggle 2× T4. Scripts: [`training/`](../../training).

| | Chat perplexity (UltraChat test) | WikiText-2 perplexity |
|---|---|---|
| Original model | 64 | 126 |
| This model | 83.1 | 689 |

## Limitations

This is a research checkpoint. It writes fluent, assistant-style English, but it often ignores the question and gets
facts wrong. At 0.1 bits per weight, most of the original model's knowledge is gone. Don't rely on it for anything.

## License

Derived from Gemma 4 by Google, which is released under the Apache 2.0 license. The Purana code is MIT-licensed.
