"""
add_merges.py - store the BPE merge table in a .prna file as tensor "tokenizer.merges" (n, 2) int32:
row i = (left token id, right token id) of merge rank i. Token ids are resolved through the file's own
"tokenizer.bytes", so the merge table only has to come from the same BPE (e.g. GPT-2's merges.txt for OPT).

usage: python tools/add_merges.py MODEL.prna merges.txt [OUT.prna]   (default: rewrite in place)
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prna


def byte_decoder():
    """GPT-2 byte-level BPE: printable unicode char -> raw byte."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def merge_pairs(meta, T, merges_path):
    by, off = np.asarray(T["tokenizer.bytes"]).tobytes(), np.asarray(T["tokenizer.offsets"])
    tid = {}
    for i in range(len(off) - 1):
        tid.setdefault(by[off[i]:off[i + 1]], i)
    dec = byte_decoder()
    pairs, skipped = [], 0
    for line in open(merges_path, encoding="utf-8"):
        if line.startswith("#version") or not line.strip():
            continue
        a, b = line.rstrip("\n").split(" ")
        a, b = bytes(dec[c] for c in a), bytes(dec[c] for c in b)
        if a in tid and b in tid and a + b in tid:
            pairs.append((tid[a], tid[b]))
        else:
            skipped += 1
    return np.array(pairs, np.int32), skipped


def main():
    src, merges = sys.argv[1], sys.argv[2]
    dst = sys.argv[3] if len(sys.argv) > 3 else src
    meta, T = prna.read(src)
    T = {k: np.array(v) for k, v in T.items()}          # copy out of the memmap before rewriting
    M, skipped = merge_pairs(meta, T, merges)
    T["tokenizer.merges"] = M
    tmp = dst + ".tmp"
    prna.write(tmp, meta, T)
    os.replace(tmp, dst)
    print(f"{dst}: added {len(M)} merges ({skipped} skipped: pieces not in this vocabulary)")


if __name__ == "__main__":
    main()
