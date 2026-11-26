"""
make_model.py - build the ready-to-run Purana model from the small LittleBit checkpoint in release/ plus a Gemma 4 GGUF.

The release folder holds only what LittleBit trained (the compressed decoder, ~27 MB). Everything else Purana needs
(tokenizer, token embedding / output head, per-layer embedding table) is read from a standard Gemma 4 E2B-it GGUF,
so nobody has to download a second copy of those 3 GB.

  1. checks the release files against release/<model>/SHA256SUMS
  2. checks the GGUF (or downloads the tested one with --download)
  3. runs tools/export_gemma4.py -> one .prna file
  4. compares the .prna with the expected SHA256 (bit-exact build) and, if purana.exe is built, runs a short test

usage:
  python tools/make_model.py --gguf path\\to\\gemma-4-E2B-it-Q4_K_M.gguf
  python tools/make_model.py --download                    (fetches the tested GGUF, 3.1 GB, into models/)
requirements: pip install -r tools/requirements.txt
"""
import argparse, hashlib, os, subprocess, sys, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GGUF_NAME = "gemma-4-E2B-it-Q4_K_M.gguf"
GGUF_URL = ("https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/"
            "f064409f340b34190993560b2168133e5dbae558/" + GGUF_NAME)      # the exact revision this release was built with
GGUF_SHA = "ac0069ebccd39925d836f24a88c0f0c858d20578c29b21ab7cedce66ee576845"

ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
ap.add_argument("--model", default=os.path.join(ROOT, "release", "gemma4-e2b-it-lb0.1"), help="release folder")
ap.add_argument("--gguf", help="Gemma 4 E2B-it GGUF (Q4_K_M or any GGUF whose per-layer table is Q5_K)")
ap.add_argument("--download", action="store_true", help=f"download the tested GGUF into models/ ({GGUF_NAME}, 3.1 GB)")
ap.add_argument("--out", help="output .prna (default: models/<release name>.prna)")
ap.add_argument("--skip-hash", action="store_true", help="do not hash the 3 GB GGUF (faster, no bit-exact check)")
args = ap.parse_args()


def sha256(path, label=None):
    h, n, size, t0 = hashlib.sha256(), 0, os.path.getsize(path), time.time()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b: break
            h.update(b); n += len(b)
            if label and size > 1 << 28:
                print(f"\r  hashing {label}: {n * 100 // size}%", end="", flush=True)
    if label and size > 1 << 28: print(f"\r  hashing {label}: done in {time.time() - t0:.0f}s")
    return h.hexdigest()


def download(url, dst):
    print(f"downloading {url}\n  -> {dst}")
    tmp = dst + ".part"
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total, n, t0 = int(r.headers.get("Content-Length", 0)), 0, time.time()
        while True:
            b = r.read(1 << 20)
            if not b: break
            f.write(b); n += len(b)
            if total:
                rate = n / max(1e-6, time.time() - t0) / 2**20
                print(f"\r  {n / 2**30:.2f} / {total / 2**30:.2f} GB  ({rate:.1f} MB/s)", end="", flush=True)
    print()
    os.replace(tmp, dst)


def ok(msg): print("  [ok]   " + msg)
def warn(msg): print("  [warn] " + msg)
def fail(msg): print("  [FAIL] " + msg); sys.exit(1)


# ---- 1. release files
name = os.path.basename(os.path.normpath(args.model))
print(f"release: {args.model}")
sums = {}
for line in open(os.path.join(args.model, "SHA256SUMS"), encoding="utf-8"):
    if line.strip() and not line.startswith("#"):
        h, f = line.split(None, 1); sums[f.strip().lstrip("*")] = h.lower()
for f, h in sums.items():
    if f.endswith(".prna") or f.endswith(".gguf"): continue
    p = os.path.join(args.model, f)
    if not os.path.exists(p): fail(f"{f} is missing")
    if sha256(p) != h: fail(f"{f} is corrupted (SHA256 mismatch) - download it again")
    ok(f)

# ---- 2. GGUF
gguf = args.gguf
if not gguf:
    gguf = os.path.join(ROOT, "models", GGUF_NAME)
    if not os.path.exists(gguf):
        if not args.download: fail(f"no GGUF given: pass --gguf PATH or --download (fetches {GGUF_NAME}, 3.1 GB)")
        os.makedirs(os.path.dirname(gguf), exist_ok=True)
        download(GGUF_URL, gguf)
print(f"GGUF: {gguf}")
if not os.path.exists(gguf): fail("GGUF not found")
exact = False
if args.skip_hash:
    warn("GGUF not hashed (--skip-hash): the result is not checked bit for bit")
else:
    exact = sha256(gguf, "GGUF") == GGUF_SHA
    if exact: ok("GGUF is the tested file (unsloth/gemma-4-E2B-it-GGUF, revision f064409)")
    else: warn("GGUF differs from the tested file; the model should still work, but it cannot be checked bit for bit")

# ---- 3. export
out = args.out or os.path.join(ROOT, "models", name + ".prna")
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
print(f"building {out} ...")
t0 = time.time()
r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "export_gemma4.py"), args.model, gguf, out])
if r.returncode != 0: fail("export failed (see the error above; requirements: pip install -r tools/requirements.txt)")
ok(f"built in {time.time() - t0:.0f}s ({os.path.getsize(out) / 2**30:.2f} GB)")

# ---- 4. checks
want = sums.get(name + ".prna")
if exact and want:
    got = sha256(out, "model")
    if got == want: ok("model is bit-identical to the published build")
    else: fail(f"model SHA256 {got} differs from the published {want}")
exe = os.path.join(ROOT, "purana.exe")
if os.path.exists(exe):
    print("quick test (purana.exe, greedy):")
    r = subprocess.run([exe, out, "--prompt", "Hello! Who are you?", "--n", "24", "--temp", "0"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines = [l for l in r.stdout.splitlines() if l.strip()]
    print("\n".join("    " + l for l in lines[-4:]))
    if r.returncode != 0: warn("purana.exe returned an error (try --cpu or --device NAME)")
else:
    print("purana.exe not built yet: run .\\build.ps1")
print(f"\ndone. chat with:  .\\purana.exe {os.path.relpath(out, ROOT)} --chat --head q4")
