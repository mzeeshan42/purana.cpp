"""
End-to-end check of the official-checkpoint path, on a tiny random OPT, CPU only, no downloads:

  official repo: patch (Dual-SVID init) -> a few SmoothSign QAT steps -> save in the official
                 packed format (as main.py's save_artifacts does) -> reload with load_quantized_model
  Purana:        export_official.py -> .prna -> purana_ref.py

The logits of the official reloaded model and of purana_ref must agree.

usage: python tests/test_official_roundtrip.py [PATH_TO_OFFICIAL_REPO]
       (or set LITTLEBIT_REPO)
"""
import argparse, json, os, sys, tempfile
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
repo = (sys.argv[1] if len(sys.argv) > 1 else os.environ.get("LITTLEBIT_REPO"))
if not repo or not os.path.isdir(repo):
    sys.exit("pass the path of a SamsungLabs/LittleBit checkout (argument or LITTLEBIT_REPO)")
sys.path.insert(0, repo)

from transformers import OPTConfig, OPTForCausalLM
from quantization.utils.quant_util import apply_littlebit_patch, load_quantized_model
import export_official, prna, purana_ref

torch.manual_seed(0)
cfg = OPTConfig(vocab_size=512, hidden_size=64, ffn_dim=256, num_hidden_layers=2, num_attention_heads=4,
                max_position_embeddings=128, word_embed_proj_dim=64, do_layer_norm_before=True)
model = OPTForCausalLM(cfg).float()
qargs = argparse.Namespace(quant_func="SmoothSign", quant_mod="LittleBitLinear", residual=True, eff_bit=2.0,
                           split_dim=1024, kv_factor=1.0, min_split_dim=8, use_itq=False, model_id="tiny-opt")
model = apply_littlebit_patch(model, qargs, do_train=True)

# a few QAT steps so latents and scales move away from their initial values
opt = torch.optim.Adam([p for n, p in model.named_parameters() if p.requires_grad and "embed" not in n], lr=1e-2)
for _ in range(20):
    ids = torch.randint(0, 512, (2, 64))
    loss = model(ids, labels=ids).loss
    opt.zero_grad(); loss.backward(); opt.step()
model.eval()

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:   # .prna stays memory-mapped on Windows
    # ---- save exactly like main.py save_artifacts (no DeepSpeed branch)
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    for k, v in state.items():
        if "packed" not in k and "shape" not in k and v.dtype == torch.float32:
            state[k] = v.to(torch.bfloat16)
    json.dump({k: getattr(qargs, k) for k in ("quant_func", "eff_bit", "split_dim", "residual", "kv_factor",
                                              "min_split_dim", "quant_mod", "use_itq")},
              open(os.path.join(d, "littlebit_config.json"), "w"))
    model.config.use_cache = True
    model.save_pretrained(d, state_dict=state, safe_serialization=True)

    # ---- official reload
    off = load_quantized_model(d, qargs, torch.float32, device="cpu").eval()
    # The official loader only casts params in its legacy branch; packed checkpoints keep bf16 layer norms,
    # which crashes in fp32 (e.g. on a T4). Same cast as its legacy branch:
    for p in off.parameters():
        if p.dtype != torch.float32: p.data = p.data.float()
    ids = torch.randint(0, 512, (1, 100))
    with torch.no_grad():
        lg_off = off(ids).logits[0].float().numpy()

    # ---- Purana export + reference
    out = os.path.join(d, "tiny.prna")
    sys.argv = ["export_official.py", d, out]
    export_official.main()
    meta, T = prna.read(out)
    ref = purana_ref.OPT(meta, T, "cpu")
    lg_ref = ref.forward(ids)[0].numpy()

rank = [m for m in model.modules() if type(m).__name__ == "LittleBitLinear"][0].split_dim
diff = np.abs(lg_off - lg_ref).max() / np.abs(lg_off).max()
same_argmax = (lg_off.argmax(-1) == lg_ref.argmax(-1)).mean()
print(f"official rank (split_dim) of a 64x64 layer at 2.0 BPW: {rank}  | prna eff. bits {meta['littlebit.eff_bit_actual']:.3f}")
print(f"logits official-reload vs purana_ref: max rel diff {diff:.2e}, same top-1 token {same_argmax:.0%}")
print("PASS" if diff < 1e-4 and same_argmax == 1.0 else "FAIL")
