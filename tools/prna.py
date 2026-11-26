"""
prna.py - reader/writer for the Purana model file format (.prna), version 1.

Layout (little-endian):
  magic "PRNA" | u32 version | u32 n_kv | u32 n_tensors
  n_kv x      : str key | u32 type | value
                  type 0 = i64, 1 = f64, 2 = str, 3 = i64 array (u32 count + i64[])
  n_tensors x : str name | u32 dtype | u32 ndim | u64 dims[ndim] | u64 offset
                  dtype 0 = f32, 1 = f16, 2 = u32, 3 = i32, 4 = u8
                  offset is relative to the start of the data section
  zero padding to ALIGN bytes, then the data section; every tensor starts at a multiple of ALIGN.
  str = u32 byte length + UTF-8 bytes.

LittleBit bit convention: bit = 1 means +1, bit = 0 means -1, least-significant bit first.
"""
import struct
import numpy as np

MAGIC, VERSION, ALIGN = b"PRNA", 1, 64
DTYPES = {0: np.float32, 1: np.float16, 2: np.uint32, 3: np.int32, 4: np.uint8}
DTYPE_ID = {np.dtype(v): k for k, v in DTYPES.items()}


def _str(s):
    b = s.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def write(path, meta: dict, tensors: dict):
    """meta: {key: int | float | str | list[int]}, tensors: {name: np.ndarray} (insertion order kept)."""
    head = [MAGIC, struct.pack("<3I", VERSION, len(meta), len(tensors))]
    for k, v in meta.items():
        if isinstance(v, bool) or isinstance(v, (int, np.integer)):
            head += [_str(k), struct.pack("<Iq", 0, int(v))]
        elif isinstance(v, (float, np.floating)):
            head += [_str(k), struct.pack("<Id", 1, float(v))]
        elif isinstance(v, str):
            head += [_str(k), struct.pack("<I", 2), _str(v)]
        elif isinstance(v, (list, tuple)):
            head += [_str(k), struct.pack("<II", 3, len(v)), np.asarray(v, np.int64).tobytes()]
        else:
            raise TypeError(f"meta {k}: unsupported type {type(v)}")
    blobs, off = [], 0
    for name, t in tensors.items():
        t = np.ascontiguousarray(t)
        if t.dtype not in DTYPE_ID:
            raise TypeError(f"tensor {name}: unsupported dtype {t.dtype}")
        head += [_str(name), struct.pack("<II", DTYPE_ID[t.dtype], t.ndim),
                 struct.pack(f"<{t.ndim}Q", *t.shape), struct.pack("<Q", off)]
        pad = (-t.nbytes) % ALIGN
        blobs += [t, b"\0" * pad]                       # arrays are written as they are (no copy of big tables)
        off += t.nbytes + pad
    head = b"".join(head)
    head += b"\0" * ((-len(head)) % ALIGN)
    with open(path, "wb") as f:
        f.write(head)
        for b in blobs:
            f.write(b if isinstance(b, bytes) else memoryview(b.reshape(-1)).cast("B"))


def read(path):
    """-> (meta dict, {name: np.ndarray}) ; arrays are views into one memory-mapped buffer."""
    buf = np.memmap(path, dtype=np.uint8, mode="r")
    mv = memoryview(buf)
    p = 0

    def take(fmt):
        nonlocal p
        v = struct.unpack_from(fmt, mv, p); p += struct.calcsize(fmt); return v

    def tstr():
        nonlocal p
        (n,) = take("<I"); s = bytes(mv[p:p + n]).decode("utf-8"); p += n; return s

    if bytes(mv[:4]) != MAGIC:
        raise ValueError("not a .prna file")
    p = 4
    ver, n_kv, n_t = take("<3I")
    if ver != VERSION:
        raise ValueError(f"unsupported .prna version {ver}")
    meta = {}
    for _ in range(n_kv):
        k = tstr(); (ty,) = take("<I")
        if ty == 0: (meta[k],) = take("<q")
        elif ty == 1: (meta[k],) = take("<d")
        elif ty == 2: meta[k] = tstr()
        elif ty == 3:
            (n,) = take("<I"); meta[k] = list(take(f"<{n}q"))
        else: raise ValueError(f"bad meta type {ty}")
    infos = []
    for _ in range(n_t):
        name = tstr(); dt, nd = take("<II"); dims = take(f"<{nd}Q"); (off,) = take("<Q")
        infos.append((name, dt, dims, off))
    data0 = p + ((-p) % ALIGN)
    tensors = {}
    for name, dt, dims, off in infos:
        dtype = np.dtype(DTYPES[dt]); n = int(np.prod(dims)) if dims else 1
        start = data0 + off
        tensors[name] = np.frombuffer(buf, dtype=dtype, count=n, offset=start).reshape(dims)
    return meta, tensors


# ------------------------------------------------------------------ bit helpers (Purana convention)
def pack_signs(M):
    """(rows, n) array of +-1 (or any sign) -> (rows, ceil(n/32)) uint32; bit 1 = +1, LSB first; pad bits = +1."""
    M = np.asarray(M)
    rows, n = M.shape
    nw = (n + 31) // 32
    bits = np.ones((rows, nw * 32), np.uint64)
    bits[:, :n] = (M >= 0)
    bits = bits.reshape(rows, nw, 32) << np.arange(32, dtype=np.uint64)
    return bits.sum(-1).astype(np.uint32)


def unpack_signs(P, n):
    """inverse of pack_signs -> (rows, n) float32 of +-1."""
    b = (P[..., None] >> np.arange(32, dtype=np.uint32)) & 1
    return b.reshape(P.shape[0], -1)[:, :n].astype(np.float32) * 2 - 1
