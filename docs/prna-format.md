# The `.prna` model format (version 1)

One little-endian file holds the whole model: hyperparameters, packed LittleBit weights, other tensors and the
tokenizer. Purana memory-maps it, so tensors are used in place. The reader and writer live in [`tools/prna.py`](../tools/prna.py).

## Layout

```
magic "PRNA" | u32 version | u32 n_kv | u32 n_tensors
n_kv      x  str key | u32 type | value
                type 0 = i64, 1 = f64, 2 = str, 3 = i64 array (u32 count + i64[count])
n_tensors x  str name | u32 dtype | u32 ndim | u64 dims[ndim] | u64 offset
                dtype 0 = f32, 1 = f16, 2 = u32, 3 = i32, 4 = u8
                offset is relative to the start of the data section
zero padding to 64 bytes, then the data section (every tensor starts at a multiple of 64)
str = u32 byte length + UTF-8 bytes
```

## LittleBit layers

Each compressed linear layer `NAME` has one or two paths, `NAME.p0` (main) and `NAME.p1` (residual):

| Tensor | Shape | Meaning |
|---|---|---|
| `NAME.pK.Vp` | `r × in/32`, u32 | signs of V, packed along the input dimension |
| `NAME.pK.UpT` | `ceil(r/32) × out`, u32 | signs of U, packed along the rank dimension |
| `NAME.pK.g` | `in`, f32 | input scale (`v2` in the official code) |
| `NAME.pK.l` | `r`, f32 | latent scale (`v1 * u2`) |
| `NAME.pK.h` | `out`, f32 | output scale (`u1`) |

`y = Σ_paths h ⊙ (sign(U) · (l ⊙ (sign(V) · (g ⊙ x))))`

Bit convention: bit 1 = +1, bit 0 = −1, least-significant bit first. The official LittleBit checkpoints use the
opposite sign (bit 1 = −1); the exporters convert.

## Metadata

- `general.arch` selects the architecture (`opt` or `gemma4`).
- Architecture keys are prefixed with the arch name, for example `gemma4.n_layer`, `gemma4.layer_type`, `gemma4.head_dim`, `gemma4.kv_src`, `gemma4.softcap` and `gemma4.embed_scale`.
- Tokenizer keys start with `tokenizer.`. They include special-token ids, and the vocabulary is stored as byte, offset and type tensors plus `merges3` (BPE merges as id triples).
- Tables that LittleBit does not train are stored in whatever format is cheapest to read:
  - Gemma's per-layer embedding table keeps its GGUF Q5_K blocks as raw `u8`.
  - The token embedding is stored as f16 and quantized to q8 or q4 when the model loads.
