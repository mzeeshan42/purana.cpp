// purana.cpp - Purana inference engine: LittleBit (.prna) models on any OpenCL GPU or an AVX2 CPU.
//              One file, no SDK, no dependencies (OpenCL is loaded at runtime from the driver).
//
// Architectures: opt    (pre-LN OPT: learned positions with offset 2, ReLU, biases, tied head)
//                gemma4 (Gemma 4 E2B text decoder: RMSNorm, 1 KV head, sliding + global attention, KV sharing,
//                        GeGLU, per-layer embeddings (table stays in the mapped file, one row per token on the CPU),
//                        soft-capped tied head; chat template built in)
//                qwen3  (Qwen3: RMSNorm, q/k head norms, grouped-query attention, SwiGLU, tied head; byte-level BPE
//                        with the Qwen2 pre-tokenizer; chat template with thinking off)
// LittleBit weights stay PACKED (32 signs per uint); kernels add or subtract activations according to each bit,
// they never rebuild a weight matrix.
//
// build:  .\build.ps1      (or: g++ -O2 -std=c++17 -static src/purana.cpp -o purana.exe)
// usage:  purana.exe MODEL.prna [options]
//   --cpu               run on the CPU (gemma4; AVX2 + FMA)    --threads N   CPU threads (default: physical cores)
//   --device NAME       substring of the OpenCL device name (default gfx804 = RX 640; gfx902 = Vega iGPU)
//   --head q8|q4|f16    token embedding / output head format on the GPU (default q8, quantized at load)
//   --kv f16|f32        KV cache format (default f16)
//   --ppl IDS.npy       perplexity over non-overlapping windows (official LittleBit protocol)
//   --windows N         only the first N windows (default all)   --ctx N   window length (default n_ctx)
//   --prompt "text"     generate after the prompt                --n N     tokens to generate (default 64)
//   --chat              interactive chat in the terminal (/reset, /exit)
//   --temp T            temperature (0 = greedy, default 0.8; chat 0.7)   --topk K  (default 40)   --seed S
//   --rep R             repetition penalty on the last 64 tokens (default 1.0; chat 1.15)
//   --bench             speed test (no sampling)                   --profile T  time each GPU stage at context T
//   --tok-test IDS.npy  tokenizer check: decode ids, re-encode, compare
//   --dump-logits IDS.npy OUT.bin   raw float32 logits for every position of the first window (for tests)
//   --raw               gemma4: send --prompt as plain text instead of a chat turn
#include <windows.h>
#include <io.h>
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <thread>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <queue>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

// ------------------------------------------------------------------ minimal OpenCL API (loaded at runtime)
typedef int32_t cl_int; typedef uint32_t cl_uint; typedef uint64_t cl_ulong;
typedef struct _cl_platform_id* cl_platform_id; typedef struct _cl_device_id* cl_device_id;
typedef struct _cl_context* cl_context; typedef struct _cl_command_queue* cl_command_queue;
typedef struct _cl_program* cl_program; typedef struct _cl_kernel* cl_kernel;
typedef struct _cl_mem* cl_mem; typedef struct _cl_event* cl_event;
#define CLAPI __stdcall
static const cl_ulong CL_DEVICE_TYPE_GPU = 1 << 2;
static const cl_uint CL_DEVICE_NAME = 0x102B, CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F, CL_PROGRAM_BUILD_LOG = 0x1183;
static const cl_ulong CL_MEM_READ_WRITE = 1, CL_MEM_READ_ONLY = 4, CL_MEM_COPY_HOST_PTR = 32;

static cl_int (CLAPI* clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
static cl_int (CLAPI* clGetDeviceIDs)(cl_platform_id, cl_ulong, cl_uint, cl_device_id*, cl_uint*);
static cl_int (CLAPI* clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*);
static cl_context (CLAPI* clCreateContext)(const intptr_t*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
static cl_command_queue (CLAPI* clCreateCommandQueue)(cl_context, cl_device_id, cl_ulong, cl_int*);
static cl_program (CLAPI* clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
static cl_int (CLAPI* clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
static cl_int (CLAPI* clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
static cl_kernel (CLAPI* clCreateKernel)(cl_program, const char*, cl_int*);
static cl_mem (CLAPI* clCreateBuffer)(cl_context, cl_ulong, size_t, void*, cl_int*);
static cl_int (CLAPI* clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*);
static cl_int (CLAPI* clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*,
                                              const size_t*, cl_uint, const cl_event*, cl_event*);
static cl_int (CLAPI* clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint,
                                           const cl_event*, cl_event*);
static cl_int (CLAPI* clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint,
                                            const cl_event*, cl_event*);
static cl_int (CLAPI* clFinish)(cl_command_queue);

static void die(const std::string& msg, int code = 0) { fprintf(stderr, "error: %s (%d)\n", msg.c_str(), code); exit(1); }
#define CK(x) do { cl_int e_ = (x); if (e_ != 0) die(#x, e_); } while (0)

static void load_opencl() {
    HMODULE h = LoadLibraryA("OpenCL.dll");
    if (!h) die("OpenCL.dll not found (GPU driver missing?)");
#define L(f) f = reinterpret_cast<decltype(f)>(GetProcAddress(h, #f)); if (!f) die("missing " #f);
    L(clGetPlatformIDs) L(clGetDeviceIDs) L(clGetDeviceInfo) L(clCreateContext) L(clCreateCommandQueue)
    L(clCreateProgramWithSource) L(clBuildProgram) L(clGetProgramBuildInfo) L(clCreateKernel) L(clCreateBuffer)
    L(clSetKernelArg) L(clEnqueueNDRangeKernel) L(clEnqueueReadBuffer) L(clEnqueueWriteBuffer) L(clFinish)
#undef L
}

// ------------------------------------------------------------------ GPU kernels
// compile-time defines: MAXT (context), NE (n_embd), KVH (1 = fp16 KV cache)
static const char* KSRC = R"CLC(
// sign select without a branch: bit 1 -> +v, bit 0 -> -v
#define SGN(v, word, b) as_float(as_uint(v) ^ ((((word) >> (b)) & 1u) ^ 1u) << 31)

#if KVH
  #define KV __global half
  #define KV_ST(v, i, p) vstore_half((v), (i), (p))
  #define KV_LD(i, p) vload_half((i), (p))
  #define KV_LD4(p) vload_half4(0, (p))
#else
  #define KV __global float
  #define KV_ST(v, i, p) ((p)[i] = (v))
  #define KV_LD(i, p) ((p)[i])
  #define KV_LD4(p) vload4(0, (p))
#endif

// mean and 1/std of x[0..D) by a 64-thread workgroup (all threads get the result)
inline void ln_stats(__global const float* x, int D, float eps, __local float* red, float* mu, float* rs) {
    const int lid = get_local_id(0);
    float s = 0.0f;
    for (int i = lid; i < D; i += 64) s += x[i];
    red[lid] = s; barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 32; k > 0; k >>= 1) { if (lid < k) red[lid] += red[lid + k]; barrier(CLK_LOCAL_MEM_FENCE); }
    const float m = red[0] / D; barrier(CLK_LOCAL_MEM_FENCE);
    s = 0.0f;
    for (int i = lid; i < D; i += 64) { const float d = x[i] - m; s += d * d; }
    red[lid] = s; barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 32; k > 0; k >>= 1) { if (lid < k) red[lid] += red[lid + k]; barrier(CLK_LOCAL_MEM_FENCE); }
    *mu = m; *rs = rsqrt(red[0] / D + eps); barrier(CLK_LOCAL_MEM_FENCE);
}

// layer norm by one 64-thread workgroup
__kernel void layernorm(__global const float* x, __global const float* w, __global const float* b,
                        __global float* y, int D, float eps) {
    __local float red[64];
    float mu, rs;
    ln_stats(x, D, eps, red, &mu, &rs);
    for (int i = get_local_id(0); i < D; i += 64) y[i] = (x[i] - mu) * rs * w[i] + b[i];
}

// stage 1 of a LittleBit linear group: t[tidx[k]] = l[k] * sum_j sign(V[k,j]) * x[j] * g[j]
// one 64-thread workgroup per 4 consecutive rank rows of the same path (they share g), so every
// x[j]*g[j] read from memory is used for 4 rows.
inline float gelu_tanh(float x) { return 0.5f * x * (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
__kernel void lb_rank(__global const uint* Vp, __global const float* x,
                      __global const float* G, __global const float* L, __global const int* goff,
                      __global const int* tidx, __global float* t, int nwin) {
    const int k = get_group_id(0) * 4, lid = get_local_id(0);
    __local float red[4][64];
    __global const float* g = G + goff[k];
    __global const uint* vr = Vp + (size_t)k * nwin;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int w = lid; w < nwin; w += 64) {
        const uint w0 = vr[w], w1 = vr[nwin + w], w2 = vr[2 * nwin + w], w3 = vr[3 * nwin + w];
        const int j0 = w * 32;
        for (int b = 0; b < 32; b++) {
            const float v = x[j0 + b] * g[j0 + b];
            a0 += SGN(v, w0, b); a1 += SGN(v, w1, b); a2 += SGN(v, w2, b); a3 += SGN(v, w3, b);
        }
    }
    red[0][lid] = a0; red[1][lid] = a1; red[2][lid] = a2; red[3][lid] = a3; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) {
        if (lid < s) { red[0][lid] += red[0][lid + s]; red[1][lid] += red[1][lid + s]; red[2][lid] += red[2][lid + s]; red[3][lid] += red[3][lid + s]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid < 4) t[tidx[k + lid]] = red[lid][0] * L[k + lid];
}

// stage 2: y[i] (op) h[i] * sum_k sign(U[i,k]) * t[k]  summed over the paths of module m, + bias
// U is stored word-major (UpT: word w of output i at U[uoff + w*dout + i]) -> coalesced reads.
// pmeta per path: toff, nw, uoff, hoff ; mmeta per module: first path, n paths, dout
// mode 0: y = out   1: y += out (residual)   2: y = relu(out)
//      3: y[i] = gelu(out_module0[i]) * out_module1[i]   (gate | up -> GeGLU, launch dout/2 threads)
//      4: y[i] = gelu(out[i]) * aux[aoff + i]
//      5: y[i] = silu(out_module0[i]) * out_module1[i]   (gate | up -> SwiGLU, launch dout/2 threads)
inline float lb_one(__global const uint* U, __global const float* t, __global const float* H,
                    __global const int* pmeta, __global const int* mmeta, __global const int* mstart,
                    __global const float* bias, int i) {
    int m = 0; while (i >= mstart[m + 1]) m++;
    const int li = i - mstart[m], p0 = mmeta[3 * m], np = mmeta[3 * m + 1], dout = mmeta[3 * m + 2];
    float out = bias[i];
    for (int p = p0; p < p0 + np; p++) {
        const int toff = pmeta[4 * p], nw = pmeta[4 * p + 1], uoff = pmeta[4 * p + 2], hoff = pmeta[4 * p + 3];
        float acc = 0.0f;
        for (int w = 0; w < nw; w++) {
            const uint word = U[uoff + w * dout + li];
            __global const float* tt = t + toff + w * 32;
            for (int b = 0; b < 32; b++) acc += SGN(tt[b], word, b);
        }
        out += H[hoff + li] * acc;
    }
    return out;
}
__kernel void lb_out(__global const uint* U, __global const float* t, __global const float* H,
                     __global const int* pmeta, __global const int* mmeta, __global const int* mstart, int nm,
                     __global const float* bias, __global float* y, int mode, __global const float* aux, int aoff) {
    const int i = get_global_id(0);
    if (mode == 3 || mode == 5) {                      // [gate | up]: GeGLU (3) or SwiGLU (5)
        if (i < mstart[1]) {
            const float gt = lb_one(U, t, H, pmeta, mmeta, mstart, bias, i);
            y[i] = (mode == 3 ? gelu_tanh(gt) : gt / (1.0f + exp(-gt))) * lb_one(U, t, H, pmeta, mmeta, mstart, bias, mstart[1] + i);
        }
        return;
    }
    if (i >= mstart[nm]) return;
    const float out = lb_one(U, t, H, pmeta, mmeta, mstart, bias, i);
    if (mode == 1) y[i] += out; else if (mode == 2) y[i] = fmax(out, 0.0f);
    else if (mode == 4) y[i] = gelu_tanh(out) * aux[aoff + i]; else y[i] = out;
}

// ---- token embedding / output head: one table, three formats
//  f16: half[V][NE]
//  q8 : char[V][NE]  + half scale per 32 values   (8.5 bits/value)
//  q4 : uchar[V][NE/2] + half scale per 32 values (4.5 bits/value); byte k of a block = element k (low
//       nibble) and element k+16 (high nibble), value = (nibble - 8) * scale
inline float row_dot(int qt, __global const half* E16, __global const char* E8, __global const uchar* E4,
                     __global const half* S, int row, int b, __local const float* xs) {
    const int nb = NE / 32;
    __local const float* xb = xs + b * 32;
    if (qt == 0) {
        __global const half* w = E16 + (size_t)row * NE + b * 32;
        float a = 0.0f;
        for (int j = 0; j < 32; j += 4) a += dot(vload_half4(0, w + j), vload4(0, xb + j));
        return a;
    }
    const float s = vload_half((size_t)row * nb + b, S);
    if (qt == 1) {
        __global const char* w = E8 + (size_t)row * NE + b * 32;
        const float16 lo = convert_float16(vload16(0, w)), hi = convert_float16(vload16(1, w));
        const float16 xl = vload16(0, xb), xh = vload16(1, xb);
        const float16 p = lo * xl + hi * xh;
        return s * (dot(p.s0123, (float4)1) + dot(p.s4567, (float4)1) + dot(p.s89ab, (float4)1) + dot(p.scdef, (float4)1));
    }
    const uchar16 q = vload16(0, E4 + (size_t)row * (NE / 2) + b * 16);
    const float16 lo = convert_float16(q & (uchar16)15) - 8.0f, hi = convert_float16(q >> (uchar16)4) - 8.0f;
    const float16 p = lo * vload16(0, xb) + hi * vload16(1, xb);
    return s * (dot(p.s0123, (float4)1) + dot(p.s4567, (float4)1) + dot(p.s89ab, (float4)1) + dot(p.scdef, (float4)1));
}

// logits = table . x  (x already layer-normed). 256 threads = 32 rows x 8 lanes; x staged in local memory.
// HEAD_ITER groups of 32 rows per workgroup (x staged once); cap > 0: y = tanh(y / cap) * cap (soft-capped logits)
#define HEAD_ITER 4
__kernel void head(int qt, __global const half* E16, __global const char* E8, __global const uchar* E4,
                   __global const half* S, __global const float* x, __global float* y, int V, float cap) {
    const int lid = get_local_id(0), lane = lid & 7;
    __local float red[256]; __local float xs[NE];
    for (int i = lid; i < NE; i += 256) xs[i] = x[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int it = 0; it < HEAD_ITER; it++) {
        const int row = (get_group_id(0) * HEAD_ITER + it) * 32 + (lid >> 3);
        float acc = 0.0f;
        if (row < V) for (int b = lane; b < NE / 32; b += 8) acc += row_dot(qt, E16, E8, E4, S, row, b, xs);
        red[lid] = acc; barrier(CLK_LOCAL_MEM_FENCE);
        for (int s = 4; s > 0; s >>= 1) { if (lane < s) red[lid] += red[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
        if (lane == 0 && row < V) y[row] = cap > 0.0f ? tanh(red[lid] / cap) * cap : red[lid];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void embed_opt(int qt, __global const half* E16, __global const char* E8, __global const uchar* E4,
                        __global const half* S, __global const half* P, int token, int pos, __global float* x) {
    const int i = get_global_id(0);
    if (i >= NE) return;
    float e;
    if (qt == 0) e = vload_half((size_t)token * NE + i, E16);
    else {
        const float s = vload_half((size_t)token * (NE / 32) + i / 32, S);
        if (qt == 1) e = E8[(size_t)token * NE + i] * s;
        else {
            const int b = i / 32, j = i % 32;
            const uchar q = E4[(size_t)token * (NE / 2) + b * 16 + (j & 15)];
            e = ((float)(j < 16 ? (q & 15) : (q >> 4)) - 8.0f) * s;
        }
    }
    x[i] = e + vload_half((size_t)pos * NE + i, P);
}

// split-K attention ("flash decoding"): workgroup (h, c) handles positions [c*64, c*64+64) of head h and
// writes a partial result (max, sum of exp, unnormalised output); attn_combine merges the chunks.
// qkv = [q | k | v] (each D = NH*HD). The chunk holding the new token first appends it to the KV cache.
__kernel void attn_part(__global const float* qkv, KV* Kc, KV* Vc,
                        __global float* pm, __global float* ps, __global float* po,
                        int pos, int D, int HD, float scale, int nch) {
    const int h = get_group_id(0) / nch, c = get_group_id(0) % nch, lid = get_local_id(0), T = pos + 1;
    __local float p[64]; __local float red[64];
    KV* Kh = Kc + (size_t)h * MAXT * HD;
    KV* Vh = Vc + (size_t)h * MAXT * HD;
    if (c == pos / 64) {
        for (int d = lid; d < HD; d += 64) { KV_ST(qkv[D + h * HD + d], pos * HD + d, Kh); KV_ST(qkv[2 * D + h * HD + d], pos * HD + d, Vh); }
        barrier(CLK_GLOBAL_MEM_FENCE);
    }
    const int s = c * 64 + lid;
    float a = -1e30f;
    if (s < T) {
        __global const float* q = qkv + h * HD; KV* kr = Kh + (size_t)s * HD;
        a = 0.0f;
        for (int d = 0; d < HD; d += 4) a += dot(vload4(0, q + d), KV_LD4(kr + d));
        a *= scale;
    }
    red[lid] = a; barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 32; k > 0; k >>= 1) { if (lid < k) red[lid] = fmax(red[lid], red[lid + k]); barrier(CLK_LOCAL_MEM_FENCE); }
    const float mx = red[0]; barrier(CLK_LOCAL_MEM_FENCE);
    const float e = s < T ? exp(a - mx) : 0.0f;
    p[lid] = e; red[lid] = e; barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 32; k > 0; k >>= 1) { if (lid < k) red[lid] += red[lid + k]; barrier(CLK_LOCAL_MEM_FENCE); }
    const int n = min(64, T - c * 64);
    for (int d = lid; d < HD; d += 64) {
        float acc = 0.0f;
        for (int j = 0; j < n; j++) acc += p[j] * KV_LD((size_t)(c * 64 + j) * HD + d, Vh);
        po[((size_t)h * nch + c) * HD + d] = acc;
    }
    if (lid == 0) { pm[h * nch + c] = mx; ps[h * nch + c] = red[0]; }
}
__kernel void attn_combine(__global const float* pm, __global const float* ps, __global const float* po,
                           __global float* out, int HD, int nch) {
    const int h = get_group_id(0), lid = get_local_id(0);
    float M = -1e30f;
    for (int c = 0; c < nch; c++) M = fmax(M, pm[h * nch + c]);
    float S = 0.0f;
    for (int c = 0; c < nch; c++) S += exp(pm[h * nch + c] - M) * ps[h * nch + c];
    for (int d = lid; d < HD; d += 64) {
        float acc = 0.0f;
        for (int c = 0; c < nch; c++) acc += exp(pm[h * nch + c] - M) * po[((size_t)h * nch + c) * HD + d];
        out[h * HD + d] = acc / S;
    }
}

// -log softmax(logits)[target] -> out[slot]   (one 256-thread workgroup)
__kernel void nll(__global const float* lg, int V, int target, __global float* out, int slot) {
    const int lid = get_local_id(0);
    __local float red[256];
    float mx = -1e30f;
    for (int i = lid; i < V; i += 256) mx = fmax(mx, lg[i]);
    red[lid] = mx; barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 128; k > 0; k >>= 1) { if (lid < k) red[lid] = fmax(red[lid], red[lid + k]); barrier(CLK_LOCAL_MEM_FENCE); }
    mx = red[0]; barrier(CLK_LOCAL_MEM_FENCE);
    float s = 0.0f;
    for (int i = lid; i < V; i += 256) s += exp(lg[i] - mx);
    red[lid] = s; barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 128; k > 0; k >>= 1) { if (lid < k) red[lid] += red[lid + k]; barrier(CLK_LOCAL_MEM_FENCE); }
    if (lid == 0) out[slot] = log(red[0]) + mx - lg[target];
}
)CLC";

// ---- Gemma 4 kernels (same program; one 64-thread workgroup per vector unless noted)
static const char* KSRC_G4 = R"CLC(
// 1 / rms(x[0..D)) (all threads get it; x fully read before the last barrier, so callers may overwrite it)
inline float rms_inv(__global const float* x, int D, float eps, __local float* red) {
    const int lid = get_local_id(0);
    float s = 0.0f;
    for (int i = lid; i < D; i += 64) { const float v = x[i]; s += v * v; }
    red[lid] = s; barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 32; k > 0; k >>= 1) { if (lid < k) red[lid] += red[lid + k]; barrier(CLK_LOCAL_MEM_FENCE); }
    const float r = rsqrt(red[0] / D + eps); barrier(CLK_LOCAL_MEM_FENCE);
    return r;
}
inline float gelu_t(float x) { return 0.5f * x * (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * x * x * x))); }

// y = rmsnorm(x) * w
__kernel void rmsnorm(__global const float* x, __global const float* w, __global float* y, int D, float eps) {
    __local float red[64];
    const float r = rms_inv(x, D, eps, red);
    for (int i = get_local_id(0); i < D; i += 64) y[i] = x[i] * r * w[i];
}
// x = (x + rmsnorm(y) * w) * s        (post-attention / post-MLP / post-PLE norm + residual (+ layer scalar))
__kernel void rms_add(__global float* x, __global const float* y, __global const float* w, int D, float eps, float s) {
    __local float red[64];
    const float r = rms_inv(y, D, eps, red);
    for (int i = get_local_id(0); i < D; i += 64) x[i] = (x[i] + y[i] * r * w[i]) * s;
}
// one workgroup per head row of length hd at buf+off: rmsnorm (* w if hasw), then rotate-half RoPE if rope
__kernel void head_norm_rope(__global float* buf, int off, __global const float* w, int hasw, int hd,
                             __global const float* inv, int rope, int pos, float eps) {
    __local float red[64];
    __global float* x = buf + off + get_group_id(0) * hd;
    const float r = rms_inv(x, hd, eps, red);
    const int h2 = hd / 2;
    for (int d = get_local_id(0); d < h2; d += 64) {
        float a = x[d] * r, b = x[d + h2] * r;
        if (hasw) { a *= w[d]; b *= w[d + h2]; }
        if (rope) {
            const float ang = (float)pos * inv[d], c = cos(ang), s = sin(ang);
            const float a2 = a * c - b * s, b2 = b * c + a * s; a = a2; b = b2;
        }
        x[d] = a; x[d + h2] = b;
    }
}
__kernel void kv_store(__global const float* src, int koff, int voff, KV* Kc, KV* Vc, int pos, int hd) {
    const int d = get_global_id(0);
    if (d >= hd) return;
    KV_ST(src[koff + d], (size_t)pos * hd + d, Kc); KV_ST(src[voff + d], (size_t)pos * hd + d, Vc);
}
// split-K attention, all query heads on ONE KV head, positions [lo, pos]; workgroup (h, c) = chunk c0 + c
__kernel void attn_g4(__global const float* q, KV* Kc, KV* Vc, __global float* pm, __global float* ps,
                      __global float* po, int pos, int lo, int c0, int HD, int nch) {
    const int h = get_group_id(0) / nch, c = get_group_id(0) % nch, lid = get_local_id(0);
    __local float p[64]; __local float red[64];
    const int base = (c0 + c) * 64, s = base + lid;
    const bool ok = s >= lo && s <= pos;
    float a = -1e30f;
    if (ok) {
        __global const float* qh = q + h * HD; KV* kr = Kc + (size_t)s * HD;
        a = 0.0f;
        for (int d = 0; d < HD; d += 4) a += dot(vload4(0, qh + d), KV_LD4(kr + d));
    }
    red[lid] = a; barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 32; k > 0; k >>= 1) { if (lid < k) red[lid] = fmax(red[lid], red[lid + k]); barrier(CLK_LOCAL_MEM_FENCE); }
    const float mx = red[0]; barrier(CLK_LOCAL_MEM_FENCE);
    const float e = ok ? exp(a - mx) : 0.0f;
    p[lid] = e; red[lid] = e; barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 32; k > 0; k >>= 1) { if (lid < k) red[lid] += red[lid + k]; barrier(CLK_LOCAL_MEM_FENCE); }
    const int j0 = max(0, lo - base), j1 = min(64, pos + 1 - base);
    for (int d = lid; d < HD; d += 64) {
        float acc = 0.0f;
        for (int j = j0; j < j1; j++) acc += p[j] * KV_LD((size_t)(base + j) * HD + d, Vc);
        po[((size_t)h * nch + c) * HD + d] = acc;
    }
    if (lid == 0) { pm[h * nch + c] = mx; ps[h * nch + c] = red[0]; }
}
// y[i] = gelu(gu[i]) * gu[n + i]      (gu = [gate | up])
__kernel void gelu_mul(__global const float* gu, __global float* y, int n) {
    const int i = get_global_id(0);
    if (i < n) y[i] = gelu_t(gu[i]) * gu[n + i];
}
// y[i] = gelu(g[i]) * ple[off + i]
__kernel void gelu_mul_ple(__global const float* g, __global const float* ple, int off, __global float* y, int n) {
    const int i = get_global_id(0);
    if (i < n) y[i] = gelu_t(g[i]) * ple[off + i];
}
// per-layer inputs, one workgroup per layer l: out = (rmsnorm(pl * sproj) * w + rows) / sqrt(2)
__kernel void ple_mix(__global const float* pl, __global const float* w, __global const float* rows, int roff,
                      __global float* out, int pd, float sproj, float eps) {
    __local float red[64];
    const int l = get_group_id(0), lid = get_local_id(0);
    __global const float* v = pl + l * pd;
    float s = 0.0f;
    for (int i = lid; i < pd; i += 64) { const float t = v[i] * sproj; s += t * t; }
    red[lid] = s; barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 32; k > 0; k >>= 1) { if (lid < k) red[lid] += red[lid + k]; barrier(CLK_LOCAL_MEM_FENCE); }
    const float r = rsqrt(red[0] / pd + eps);
    for (int i = lid; i < pd; i += 64)
        out[l * pd + i] = (v[i] * sproj * r * w[i] + rows[roff + l * pd + i]) * 0.7071067811865476f;
}
__kernel void embed_scaled(int qt, __global const half* E16, __global const char* E8, __global const uchar* E4,
                           __global const half* S, int token, float scale, __global float* x) {
    const int i = get_global_id(0);
    if (i >= NE) return;
    float e;
    if (qt == 0) e = vload_half((size_t)token * NE + i, E16);
    else {
        const float s = vload_half((size_t)token * (NE / 32) + i / 32, S);
        if (qt == 1) e = E8[(size_t)token * NE + i] * s;
        else {
            const int b = i / 32, j = i % 32;
            const uchar q = E4[(size_t)token * (NE / 2) + b * 16 + (j & 15)];
            e = ((float)(j < 16 ? (q & 15) : (q >> 4)) - 8.0f) * s;
        }
    }
    x[i] = e * scale;
}
__kernel void softcap(__global float* y, int n, float cap) {
    const int i = get_global_id(0);
    if (i < n) y[i] = tanh(y[i] / cap) * cap;
}

// ---- fused jobs (v2)
// 1 / rms over a 256-thread workgroup
inline float rms_inv256(__global const float* x, int D, float eps, __local float* red) {
    const int lid = get_local_id(0);
    float s = 0.0f;
    for (int i = lid; i < D; i += 256) { const float v = x[i]; s += v * v; }
    red[lid] = s; barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = 128; k > 0; k >>= 1) { if (lid < k) red[lid] += red[lid + k]; barrier(CLK_LOCAL_MEM_FENCE); }
    const float r = rsqrt(red[0] / D + eps); barrier(CLK_LOCAL_MEM_FENCE);
    return r;
}
// x = (x + rmsnorm(y) * w1) * s ; then, if w2 is given (donorm), a = rmsnorm(x) * w2   (one 256-thread workgroup)
__kernel void rms_add_norm(__global float* x, __global const float* y, __global const float* w1, float s,
                           __global const float* w2, __global float* a, int D, float eps, int donorm) {
    __local float red[256];
    const float r = rms_inv256(y, D, eps, red);
    for (int i = get_local_id(0); i < D; i += 256) x[i] = (x[i] + y[i] * r * w1[i]) * s;
    if (!donorm) return;
    barrier(CLK_GLOBAL_MEM_FENCE);
    const float r2 = rms_inv256(x, D, eps, red);
    for (int i = get_local_id(0); i < D; i += 256) a[i] = x[i] * r2 * w2[i];
}
// a = rmsnorm(x) * w   (256 threads)
__kernel void rmsnorm256(__global const float* x, __global const float* w, __global float* a, int D, float eps) {
    __local float red[256];
    const float r = rms_inv256(x, D, eps, red);
    for (int i = get_local_id(0); i < D; i += 256) a[i] = x[i] * r * w[i];
}
// after the q(kv) projection, one 64-thread workgroup per row of buf = [q heads | k | v]:
//   q heads: rmsnorm * qn, RoPE (in place)   k: rmsnorm * kn, RoPE, -> K cache   v: rmsnorm, -> V cache
__kernel void qkv_post(__global float* buf, __global const float* qn, __global const float* kn, int nh, int hd,
                       __global const float* inv, int pos, float eps, KV* Kc, KV* Vc) {
    __local float red[64];
    const int g = get_group_id(0);
    __global float* x = buf + g * hd;
    const float r = rms_inv(x, hd, eps, red);
    const int h2 = hd / 2;
    __global const float* w = g < nh ? qn : kn;
    for (int d = get_local_id(0); d < h2; d += 64) {
        float a = x[d] * r, b = x[d + h2] * r;
        if (g <= nh) {
            a *= w[d]; b *= w[d + h2];
            const float ang = (float)pos * inv[d], c = cos(ang), s = sin(ang);
            const float a2 = a * c - b * s, b2 = b * c + a * s; a = a2; b = b2;
        }
        if (g < nh) { x[d] = a; x[d + h2] = b; }
        else if (g == nh) { KV_ST(a, (size_t)pos * hd + d, Kc); KV_ST(b, (size_t)pos * hd + d + h2, Kc); }
        else { KV_ST(a, (size_t)pos * hd + d, Vc); KV_ST(b, (size_t)pos * hd + d + h2, Vc); }
    }
}
// split-K attention with all query heads of the ONE KV head in one 256-thread workgroup per 64-position chunk:
// each K and V row is read once for all heads. Positions [lo, pos]; chunk c0 + c.
#define AH 8
__kernel void attn_mq(__global const float* q, KV* Kc, KV* Vc, __global float* pm, __global float* ps,
                      __global float* po, int pos, int lo, int c0, int HD, int nh, int nch) {
    __local float qs[AH * 512];
    __local float sc[AH][64];
    __local float part[4][AH][64];
    __local float hm[AH], hsum[AH];
    const int c = get_group_id(0), lid = get_local_id(0), base = (c0 + c) * 64;
    for (int i = lid; i < nh * HD; i += 256) qs[i] = q[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    {   // scores: thread = (position j, quarter qd of the head dimension)
        const int j = lid & 63, qd = lid >> 6, s = base + j;
        float acc[AH];
        for (int h = 0; h < AH; h++) acc[h] = 0.0f;
        if (s >= lo && s <= pos) {
            KV* kr = Kc + (size_t)s * HD;
            const int d0 = qd * (HD / 4), d1 = d0 + HD / 4;
            for (int d = d0; d < d1; d += 4) {
                const float4 k = KV_LD4(kr + d);
                for (int h = 0; h < AH; h++) if (h < nh) acc[h] += dot(vload4(0, qs + h * HD + d), k);
            }
        }
        for (int h = 0; h < AH; h++) part[qd][h][j] = acc[h];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int idx = lid; idx < AH * 64; idx += 256) {
        const int h = idx >> 6, j = idx & 63, s = base + j;
        sc[h][j] = (h < nh && s >= lo && s <= pos) ? (part[0][h][j] + part[1][h][j]) + (part[2][h][j] + part[3][h][j]) : -1e30f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    {   // per head: max, exp, sum over the chunk; 32 threads per head, tree reductions
        const int h = lid >> 5, l = lid & 31;
        __local float* r = &part[0][0][0];            // scores are in sc now: reuse part as scratch [8][32]
        r[lid] = fmax(sc[h][l], sc[h][l + 32]); barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 16; k > 0; k >>= 1) { if (l < k) r[lid] = fmax(r[lid], r[lid + k]); barrier(CLK_LOCAL_MEM_FENCE); }
        const float m = r[h * 32]; barrier(CLK_LOCAL_MEM_FENCE);
        const float e0 = sc[h][l] > -1e29f ? exp(sc[h][l] - m) : 0.0f, e1 = sc[h][l + 32] > -1e29f ? exp(sc[h][l + 32] - m) : 0.0f;
        sc[h][l] = e0; sc[h][l + 32] = e1;
        r[lid] = e0 + e1; barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 16; k > 0; k >>= 1) { if (l < k) r[lid] += r[lid + k]; barrier(CLK_LOCAL_MEM_FENCE); }
        if (l == 0 && h < nh) { hm[h] = m; hsum[h] = r[lid]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const int j0 = max(0, lo - base), j1 = min(64, pos + 1 - base);
    for (int d = lid; d < HD; d += 256) {
        float o[AH];
        for (int h = 0; h < AH; h++) o[h] = 0.0f;
        for (int j = j0; j < j1; j++) {
            const float v = KV_LD((size_t)(base + j) * HD + d, Vc);
            for (int h = 0; h < AH; h++) o[h] += sc[h][j] * v;
        }
        for (int h = 0; h < nh; h++) po[((size_t)h * nch + c) * HD + d] = o[h];
    }
    if (lid < nh) { pm[lid * nch + c] = hm[lid]; ps[lid * nch + c] = hsum[lid]; }
}

// ---- Qwen3 (grouped-query attention, nkv KV heads with their own cache rows)
// after the qkv projection, one 64-thread workgroup per row of buf = [q heads | k heads | v heads]:
//   q: rmsnorm * qn, RoPE (in place)   k: rmsnorm * kn, RoPE -> K cache of its head   v: as is -> V cache
__kernel void qkv_post_gqa(__global float* buf, __global const float* qn, __global const float* kn, int nh, int nkv,
                           int hd, __global const float* inv, int pos, float eps, KV* Kc, KV* Vc) {
    __local float red[64];
    const int g = get_group_id(0), h2 = hd / 2;
    __global float* x = buf + g * hd;
    const int isq = g < nh, isk = !isq && g < nh + nkv;
    const float r = (isq || isk) ? rms_inv(x, hd, eps, red) : 1.0f;
    __global const float* w = isq ? qn : kn;
    const size_t kvo = (size_t)(isk ? g - nh : g - nh - nkv) * MAXT * hd + (size_t)pos * hd;
    for (int d = get_local_id(0); d < h2; d += 64) {
        float a = x[d], b = x[d + h2];
        if (isq || isk) {
            a *= r * w[d]; b *= r * w[d + h2];
            const float ang = (float)pos * inv[d], c = cos(ang), s = sin(ang);
            const float a2 = a * c - b * s, b2 = b * c + a * s; a = a2; b = b2;
        }
        if (isq) { x[d] = a; x[d + h2] = b; }
        else if (isk) { KV_ST(a, kvo + d, Kc); KV_ST(b, kvo + d + h2, Kc); }
        else { KV_ST(a, kvo + d, Vc); KV_ST(b, kvo + d + h2, Vc); }
    }
}
// split-K attention, grouped: workgroup (kv head kh, chunk c) handles the nh query heads of kv head kh over
// positions [c*64, c*64+64) (causal, all positions 0..pos). Partials per global head kh*nh + h for attn_combine.
__kernel void attn_gqa(__global const float* qall, KV* Kall, KV* Vall, __global float* pm, __global float* ps,
                       __global float* po, int pos, int HD, int nh, int nch, float scale) {
    __local float qs[AH * 512];
    __local float sc[AH][64];
    __local float part[4][AH][64];
    __local float hm[AH], hsum[AH];
    const int kh = get_group_id(0) / nch, c = get_group_id(0) % nch, lid = get_local_id(0), base = c * 64;
    __global const float* q = qall + (size_t)kh * nh * HD;
    KV* Kc = Kall + (size_t)kh * MAXT * HD; KV* Vc = Vall + (size_t)kh * MAXT * HD;
    for (int i = lid; i < nh * HD; i += 256) qs[i] = q[i] * scale;
    barrier(CLK_LOCAL_MEM_FENCE);
    {
        const int j = lid & 63, qd = lid >> 6, s = base + j;
        float acc[AH];
        for (int h = 0; h < AH; h++) acc[h] = 0.0f;
        if (s <= pos) {
            KV* kr = Kc + (size_t)s * HD;
            const int d0 = qd * (HD / 4), d1 = d0 + HD / 4;
            for (int d = d0; d < d1; d += 4) {
                const float4 k = KV_LD4(kr + d);
                for (int h = 0; h < AH; h++) if (h < nh) acc[h] += dot(vload4(0, qs + h * HD + d), k);
            }
        }
        for (int h = 0; h < AH; h++) part[qd][h][j] = acc[h];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int idx = lid; idx < AH * 64; idx += 256) {
        const int h = idx >> 6, j = idx & 63, s = base + j;
        sc[h][j] = (h < nh && s <= pos) ? (part[0][h][j] + part[1][h][j]) + (part[2][h][j] + part[3][h][j]) : -1e30f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    {
        const int h = lid >> 5, l = lid & 31;
        __local float* r = &part[0][0][0];
        r[lid] = fmax(sc[h][l], sc[h][l + 32]); barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 16; k > 0; k >>= 1) { if (l < k) r[lid] = fmax(r[lid], r[lid + k]); barrier(CLK_LOCAL_MEM_FENCE); }
        const float m = r[h * 32]; barrier(CLK_LOCAL_MEM_FENCE);
        const float e0 = sc[h][l] > -1e29f ? exp(sc[h][l] - m) : 0.0f, e1 = sc[h][l + 32] > -1e29f ? exp(sc[h][l + 32] - m) : 0.0f;
        sc[h][l] = e0; sc[h][l + 32] = e1;
        r[lid] = e0 + e1; barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 16; k > 0; k >>= 1) { if (l < k) r[lid] += r[lid + k]; barrier(CLK_LOCAL_MEM_FENCE); }
        if (l == 0 && h < nh) { hm[h] = m; hsum[h] = r[lid]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const int j1 = min(64, pos + 1 - base);
    for (int d = lid; d < HD; d += 256) {
        float o[AH];
        for (int h = 0; h < AH; h++) o[h] = 0.0f;
        for (int j = 0; j < j1; j++) {
            const float v = KV_LD((size_t)(base + j) * HD + d, Vc);
            for (int h = 0; h < AH; h++) o[h] += sc[h][j] * v;
        }
        for (int h = 0; h < nh; h++) po[((size_t)(kh * nh + h) * nch + c) * HD + d] = o[h];
    }
    if (lid < nh) { pm[(kh * nh + lid) * nch + c] = hm[lid]; ps[(kh * nh + lid) * nch + c] = hsum[lid]; }
}

// tiled version, sized at build time for the model: GQ query heads per KV head, head dim GHD (both from the
// program options). Workgroup (kv head kh, chunk c) walks tpw tiles of 64 positions with an online softmax, so
// there are few workgroups and few partials. 256 threads: scores = 4 threads per position (GHD/4 dims each),
// output = thread (d, half) over every other position of the tile, accumulators kept in registers.
#ifndef GQ
  #define GQ 1
#endif
#ifndef GHD
  #define GHD 64
#endif
__kernel void attn_gqa_t(__global const float* qall, KV* Kall, KV* Vall, __global float* pm, __global float* ps,
                         __global float* po, int pos, int nch, int tpw, float scale) {
    __local float qs[GQ * GHD];
    __local float part[4][GQ][64];
    __local float sc[GQ][64];
    __local float tm[GQ], alpha[GQ], runM[GQ], runS[GQ];
    __local float ored[GQ][GHD];
    const int kh = get_group_id(0) / nch, c = get_group_id(0) % nch, lid = get_local_id(0);
    __global const float* q = qall + (size_t)kh * GQ * GHD;
    KV* Kc = Kall + (size_t)kh * MAXT * GHD; KV* Vc = Vall + (size_t)kh * MAXT * GHD;
    for (int i = lid; i < GQ * GHD; i += 256) qs[i] = q[i] * scale;
    if (lid < GQ) { runM[lid] = -1e30f; runS[lid] = 0.0f; }
    const int d = lid % GHD, jh = lid / GHD, NJ = 256 / GHD;         // output role: dim d, every NJ-th position
    float o[GQ];
    for (int h = 0; h < GQ; h++) o[h] = 0.0f;
    barrier(CLK_LOCAL_MEM_FENCE);
    const int t0 = c * tpw;
    for (int t = t0; t < t0 + tpw; t++) {
        const int base = t * 64;
        if (base > pos) break;
        {   // scores: position j, quarter qd of the head dim
            const int j = lid & 63, qd = lid >> 6, s = base + j;
            float acc[GQ];
            for (int h = 0; h < GQ; h++) acc[h] = 0.0f;
            if (s <= pos) {
                KV* kr = Kc + (size_t)s * GHD + qd * (GHD / 4);
                for (int e = 0; e < GHD / 4; e += 4) {
                    const float4 k = KV_LD4(kr + e);
                    for (int h = 0; h < GQ; h++) acc[h] += dot(vload4(0, qs + h * GHD + qd * (GHD / 4) + e), k);
                }
            }
            for (int h = 0; h < GQ; h++) part[qd][h][j] = acc[h];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < GQ * 64) {
            const int h = lid >> 6, j = lid & 63;
            sc[h][j] = base + j <= pos ? (part[0][h][j] + part[1][h][j]) + (part[2][h][j] + part[3][h][j]) : -1e30f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < GQ) {                                   // tile max, new running max, rescale factor
            float m = sc[lid][0];
            for (int j = 1; j < 64; j++) m = fmax(m, sc[lid][j]);
            const float M = fmax(runM[lid], m);
            alpha[lid] = exp(runM[lid] - M); runM[lid] = M; tm[lid] = M;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < GQ * 64) {
            const int h = lid >> 6, j = lid & 63;
            sc[h][j] = sc[h][j] > -1e29f ? exp(sc[h][j] - tm[h]) : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < GQ) {
            float s = 0.0f;
            for (int j = 0; j < 64; j++) s += sc[lid][j];
            runS[lid] = runS[lid] * alpha[lid] + s;
        }
        const int jn = min(64, pos + 1 - base);
        for (int h = 0; h < GQ; h++) o[h] *= alpha[h];
        for (int j = jh; j < jn; j += NJ) {
            const float v = KV_LD((size_t)(base + j) * GHD + d, Vc);
            for (int h = 0; h < GQ; h++) o[h] += sc[h][j] * v;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < NJ; r++) {                        // sum the NJ partial outputs of each dim
        if (jh == r) for (int h = 0; h < GQ; h++) ored[h][d] = (r ? ored[h][d] : 0.0f) + o[h];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = lid; i < GQ * GHD; i += 256) {
        const int h = i / GHD, dd = i % GHD;
        po[((size_t)(kh * GQ + h) * nch + c) * GHD + dd] = ored[h][dd];
    }
    if (lid < GQ) { pm[(kh * GQ + lid) * nch + c] = runM[lid]; ps[(kh * GQ + lid) * nch + c] = runS[lid]; }
}
)CLC";

// ------------------------------------------------------------------ GPU helpers
static cl_context CTX; static cl_command_queue Q; static cl_device_id DEV;
static size_t GPU_BYTES = 0;

static cl_mem buf(size_t bytes, const void* host = nullptr) {
    cl_int e;
    if (bytes == 0) bytes = 4;
    cl_mem m = clCreateBuffer(CTX, host ? (CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR) : CL_MEM_READ_WRITE,
                              bytes, const_cast<void*>(host), &e);
    CK(e);
    if (!host) { std::vector<char> z(bytes, 0); CK(clEnqueueWriteBuffer(Q, m, 1, 0, bytes, z.data(), 0, nullptr, nullptr)); }
    GPU_BYTES += bytes;
    return m;
}
template <class T> static cl_mem buf(const std::vector<T>& v) { return buf(v.size() * sizeof(T), v.data()); }

static void setarg(cl_kernel k, cl_uint i, cl_mem m) { CK(clSetKernelArg(k, i, sizeof(cl_mem), &m)); }
static void setarg(cl_kernel k, cl_uint i, int v) { CK(clSetKernelArg(k, i, sizeof(int), &v)); }
static void setarg(cl_kernel k, cl_uint i, float v) { CK(clSetKernelArg(k, i, sizeof(float), &v)); }
template <class... A> static void run(cl_kernel k, size_t global, size_t local, A... a) {
    cl_uint i = 0;
    (setarg(k, i++, a), ...);
    CK(clEnqueueNDRangeKernel(Q, k, 1, nullptr, &global, local ? &local : nullptr, 0, nullptr, nullptr));
}
static size_t up(size_t n, size_t m) { return (n + m - 1) / m * m; }
static cl_kernel K_rank, K_out, K_head, K_embed, K_nll, K_apart, K_acomb, K_ln;
static cl_kernel K_rms, K_rmsadd, K_hnr, K_kvs, K_ag4, K_gm, K_gmp, K_plemix, K_embs, K_cap;   // gemma4
static cl_kernel K_ran, K_rms256, K_qkvp, K_amq;                                                  // gemma4, fused
static cl_kernel K_qkvg, K_agqa, K_agt;                                                            // qwen3
static cl_uint NCU = 8;                                                                            // GPU compute units
static void run_head_any(int qt, cl_mem E16, cl_mem E8, cl_mem E4, cl_mem ES, cl_mem x, cl_mem y, int V, float cap) {
    run(K_head, up(V, 32 * 4) / 32 / 4 * 256, 256, qt, E16, E8, E4, ES, x, y, V, cap);
}

// fp16 <-> fp32 on the CPU (no F16C needed)
static float h2f(uint16_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 31, m = h & 1023;
    uint32_t f;
    if (e == 0) { if (!m) f = s; else { int k = -1; uint32_t mm = m; do { mm <<= 1; k++; } while (!(mm & 1024)); f = s | ((112 - k) << 23) | ((mm & 1023) << 13); } }
    else if (e == 31) f = s | 0x7F800000u | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r;
}
static uint16_t f2h(float v) {
    uint32_t f; memcpy(&f, &v, 4);
    const uint32_t s = (f >> 16) & 0x8000u; int e = (int)((f >> 23) & 255) - 112; uint32_t m = f & 0x7FFFFFu;
    if (e <= 0) { if (e < -10) return (uint16_t)s; m |= 0x800000u; const int sh = 14 - e; uint32_t r = m >> sh; if ((m >> (sh - 1)) & 1) r++; return (uint16_t)(s | r); }
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    uint32_t r = s | (e << 10) | (m >> 13);
    if (m & 0x1000u) r++;                                        // round half up (ties are rare here)
    return (uint16_t)r;
}

// ------------------------------------------------------------------ .prna reader
struct Tensor { int dtype = -1; std::vector<uint64_t> dims; const char* data = nullptr; size_t n = 0; };
struct Prna {
    const char* raw = nullptr; size_t size = 0;           // the whole file, memory-mapped (big tables are paged in on use)
    std::map<std::string, int64_t> ints; std::map<std::string, double> flts; std::map<std::string, std::string> strs;
    std::map<std::string, std::vector<int64_t>> arrs;
    std::map<std::string, Tensor> T;

    explicit Prna(const char* fn) {
        HANDLE f = CreateFileA(fn, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (f == INVALID_HANDLE_VALUE) die(std::string("cannot open ") + fn);
        LARGE_INTEGER sz; if (!GetFileSizeEx(f, &sz)) die("cannot get file size");
        size = (size_t)sz.QuadPart;
        HANDLE mp = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mp) die(std::string("cannot map ") + fn);
        raw = (const char*)MapViewOfFile(mp, FILE_MAP_READ, 0, 0, 0);
        if (!raw) die(std::string("cannot map ") + fn);         // the mapping lives as long as the process
        size_t p = 0;
        auto u32 = [&] { uint32_t v; memcpy(&v, raw + p, 4); p += 4; return v; };
        auto u64 = [&] { uint64_t v; memcpy(&v, raw + p, 8); p += 8; return v; };
        auto str = [&] { uint32_t n = u32(); std::string s(raw + p, n); p += n; return s; };
        if (size < 16 || memcmp(raw, "PRNA", 4)) die("not a .prna file");
        p = 4;
        if (u32() != 1) die("unsupported .prna version");
        uint32_t nkv = u32(), nt = u32();
        for (uint32_t i = 0; i < nkv; i++) {
            std::string k = str(); uint32_t ty = u32();
            if (ty == 0) ints[k] = (int64_t)u64();
            else if (ty == 1) { double d; uint64_t b = u64(); memcpy(&d, &b, 8); flts[k] = d; }
            else if (ty == 2) strs[k] = str();
            else if (ty == 3) { uint32_t n = u32(); std::vector<int64_t> a(n); memcpy(a.data(), raw + p, 8 * (size_t)n); p += 8 * (size_t)n; arrs[k] = a; }
            else die("bad metadata type");
        }
        std::vector<std::pair<std::string, uint64_t>> offs;
        for (uint32_t i = 0; i < nt; i++) {
            std::string name = str(); Tensor t; t.dtype = (int)u32(); uint32_t nd = u32();
            t.n = 1; for (uint32_t d = 0; d < nd; d++) { t.dims.push_back(u64()); t.n *= t.dims.back(); }
            offs.push_back({name, u64()}); T[name] = t;
        }
        const size_t data0 = up(p, 64);
        for (auto& [name, off] : offs) T[name].data = raw + data0 + off;
    }
    double f(const std::string& k) const { auto it = flts.find(k); if (it == flts.end()) die("missing key " + k); return it->second; }
    const std::vector<int64_t>& a(const std::string& k) const { auto it = arrs.find(k); if (it == arrs.end()) die("missing key " + k); return it->second; }
    bool has(const std::string& k) const { return T.count(k) > 0; }
    const Tensor& get(const std::string& k, int dtype) const {
        auto it = T.find(k); if (it == T.end()) die("missing tensor " + k);
        if (it->second.dtype != dtype) die("wrong dtype for " + k);
        return it->second;
    }
    template <class V> std::vector<V> vec(const std::string& k, int dtype) const {
        const Tensor& t = get(k, dtype); std::vector<V> v(t.n); memcpy(v.data(), t.data, t.n * sizeof(V)); return v;
    }
    int64_t i(const std::string& k) const { auto it = ints.find(k); if (it == ints.end()) die("missing key " + k); return it->second; }
};
enum { F32 = 0, F16 = 1, U32 = 2, I32 = 3, U8 = 4 };

// int32 / int64 1-D .npy
static std::vector<int> load_npy_ids(const char* fn) {
    FILE* f = fopen(fn, "rb"); if (!f) die(std::string("cannot open ") + fn);
    char mg[8]; if (fread(mg, 1, 8, f) != 8 || memcmp(mg, "\x93NUMPY", 6)) die("not a .npy file");
    uint32_t hl = 0;
    if (mg[6] == 1) { uint16_t h; fread(&h, 2, 1, f); hl = h; } else fread(&hl, 4, 1, f);
    std::string hdr(hl, ' '); fread(&hdr[0], 1, hl, f);
    const bool i64 = hdr.find("<i8") != std::string::npos;
    if (!i64 && hdr.find("<i4") == std::string::npos) die("npy must be int32 or int64");
    std::vector<int> ids;
    if (i64) { int64_t v; while (fread(&v, 8, 1, f) == 1) ids.push_back((int)v); }
    else { int32_t v; while (fread(&v, 4, 1, f) == 1) ids.push_back(v); }
    fclose(f);
    return ids;
}

// ------------------------------------------------------------------ LittleBit linear group
// Several LittleBit linears that read the same input, run as ONE rank launch + ONE output launch.
// Output = modules concatenated (e.g. [q | k | v]). Optionally a layer norm of the input is fused in.
struct LBGroup {
    int din = 0, dout = 0, R = 0, nm = 0; size_t bytes = 0;
    cl_mem Vp, U, G, L, H, goff, tidx, pmeta, mmeta, mstart, t, bias;

    void load(const Prna& M, const std::vector<std::string>& names) {
        std::vector<uint32_t> Vall, Uall; std::vector<float> Gall, Lall, Hall, Ball;
        std::vector<int> go, ti, pm, mm, ms{0};
        int toff = 0, uoff = 0, hoff = 0, np = 0;
        for (auto& nm_ : names) {
            const int p0 = np; int dm = -1;
            for (int p = 0; M.has(nm_ + ".p" + std::to_string(p) + ".Vp"); p++, np++) {
                const std::string pre = nm_ + ".p" + std::to_string(p) + ".";
                const Tensor& V = M.get(pre + "Vp", U32); const Tensor& Ut = M.get(pre + "UpT", U32);
                auto h = M.vec<float>(pre + "h", F32), g = M.vec<float>(pre + "g", F32), l = M.vec<float>(pre + "l", F32);
                const int r = (int)l.size(), di = (int)g.size(), dd = (int)h.size(), nwin = (int)V.dims[1], nwr = (int)Ut.dims[0];
                if (di % 32) die(nm_ + ": input size must be a multiple of 32");
                if (din && di != din) die(nm_ + ": modules in a group must share the input size");
                if ((int)V.dims[0] != r || nwin != di / 32 || (int)Ut.dims[1] != dd || nwr != (r + 31) / 32) die(nm_ + ": bad shapes");
                din = di; dm = dd;
                const uint32_t* vp = (const uint32_t*)V.data; Vall.insert(Vall.end(), vp, vp + V.n);
                const uint32_t* uw = (const uint32_t*)Ut.data; Uall.insert(Uall.end(), uw, uw + Ut.n);
                const int gbase = (int)Gall.size();
                Gall.insert(Gall.end(), g.begin(), g.end()); Hall.insert(Hall.end(), h.begin(), h.end());
                // rows are processed 4 at a time: pad to a multiple of 4 with zero rows (l = 0) that write
                // 0 into unused rank slots (r rounded up to 4 <= nwr*32, and those slots are 0 anyway)
                const int rp = (r + 3) / 4 * 4;
                Vall.insert(Vall.end(), (size_t)(rp - r) * nwin, 0u);
                for (int k = 0; k < rp; k++) { go.push_back(gbase); ti.push_back(toff + k); Lall.push_back(k < r ? l[k] : 0.0f); }
                pm.insert(pm.end(), {toff, nwr, uoff, hoff});
                toff += nwr * 32; uoff += nwr * dd; hoff += dd; R += rp;
                bytes += (V.n + Ut.n) * 4 + 2 * (size_t)(dd + di + r);
            }
            if (dm < 0) die("missing LittleBit layer " + nm_);
            mm.insert(mm.end(), {p0, np - p0, dm});
            if (M.has(nm_ + ".bias")) { auto b = M.vec<float>(nm_ + ".bias", F32); Ball.insert(Ball.end(), b.begin(), b.end()); }
            else Ball.insert(Ball.end(), dm, 0.0f);
            dout += dm; ms.push_back(dout); nm++;
        }
        Vp = buf(Vall); U = buf(Uall); G = buf(Gall); L = buf(Lall); H = buf(Hall); goff = buf(go); tidx = buf(ti);
        pmeta = buf(pm); mmeta = buf(mm); mstart = buf(ms); bias = buf(Ball);
        t = buf((size_t)toff * 4);            // padded rank slots stay 0 (pad bits in UpT are +1)
    }
    // mode: see lb_out (3 = GeGLU of a [gate | up] group, 4 = gelu(out) * aux[aoff + i])
    void operator()(cl_mem x, cl_mem y, int mode, cl_mem aux = nullptr, int aoff = 0) {
        run(K_rank, (size_t)R / 4 * 64, 64, Vp, x, G, L, goff, tidx, t, din / 32);
        // without aux, bind another read-only buffer: binding y twice (as output and as const input) makes the Vega
        // (gfx902) compiler produce wrong results
        run(K_out, up(mode == 3 || mode == 5 ? dout / 2 : dout, 64), 64, U, t, H, pmeta, mmeta, mstart, nm, bias, y, mode, aux ? aux : t, aoff);
    }
};

// ------------------------------------------------------------------ model interface
static int MAXT = 2048;
struct Model {
    int V = 0, qt = 1;
    cl_mem logits = nullptr, nllb = nullptr;
    size_t lb_bytes = 0, head_bytes = 0, kv_bytes = 0;
    std::vector<float> host_logits;
    virtual ~Model() {}
    virtual void step(int token, int p) = 0;          // queue one token at position p (KV cache holds 0..p-1)
    virtual int launches() const = 0;                  // GPU jobs per token
    virtual std::string describe() const = 0;
    virtual const float* read_logits() {
        CK(clEnqueueReadBuffer(Q, logits, 1, 0, (size_t)V * 4, host_logits.data(), 0, nullptr, nullptr));
        return host_logits.data();
    }
};

// token embedding / tied head table: fp16 in the file; on the GPU as f16, or q8 / q4 quantized at load
// q8: int8 + half scale per 32 values; q4: byte k of a block = element k (low nibble) | element k+16 (high), value (n-8)*s
struct HostTable { std::vector<uint16_t> sc; std::vector<int8_t> q8; std::vector<uint8_t> q4; };
static void quantize_table(const Tensor& te, int qt, HostTable& h) {
    const uint16_t* src = (const uint16_t*)te.data;       // 32 values per block, absmax scale
    const size_t nb = te.n / 32;
    std::vector<uint16_t>& sc = h.sc; std::vector<int8_t>& q8 = h.q8; std::vector<uint8_t>& q4 = h.q4;
    sc.resize(nb);
    if (qt == 1) q8.resize(te.n); else q4.resize(te.n / 2);
    float w[32];
    for (size_t b = 0; b < nb; b++) {
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) { w[j] = h2f(src[b * 32 + j]); amax = std::max(amax, fabsf(w[j])); }
        const float s = amax / (qt == 1 ? 127.0f : 7.0f);
        const uint16_t sh = f2h(s); const float sr = h2f(sh), inv = sr > 0 ? 1.0f / sr : 0.0f;
        sc[b] = sh;
        for (int j = 0; j < 32; j++) {
            if (qt == 1) q8[b * 32 + j] = (int8_t)std::clamp((int)lrintf(w[j] * inv), -127, 127);
            else {
                const uint8_t n = (uint8_t)(std::clamp((int)lrintf(w[j] * inv), -8, 7) + 8);
                uint8_t& byte = q4[b * 16 + (j & 15)];
                byte = j < 16 ? (uint8_t)((byte & 0xF0) | n) : (uint8_t)((byte & 0x0F) | (n << 4));
            }
        }
    }
}
struct Table { cl_mem E16, E8, E4, ES; size_t bytes = 0; int V = 0; };
static Table load_table(const Prna& M, const char* name, int qt) {
    const Tensor& te = M.get(name, F16);
    Table tb; tb.V = (int)te.dims[0];
    cl_mem dummy = buf(64);
    tb.E16 = tb.E8 = tb.E4 = tb.ES = dummy;
    if (qt == 0) { tb.E16 = buf(te.n * 2, te.data); tb.bytes = te.n * 2; return tb; }
    HostTable h; quantize_table(te, qt, h);
    tb.ES = buf(h.sc);
    if (qt == 1) tb.E8 = buf(h.q8); else tb.E4 = buf(h.q4);
    tb.bytes = h.sc.size() * 2 + (qt == 1 ? h.q8.size() : h.q4.size());
    return tb;
}

// ------------------------------------------------------------------ OPT model
struct OPT : Model {
    int NL, D, NH, HD, FF, NCTX, POFF; float eps; bool kvh;
    struct Layer { cl_mem ln1w, ln1b, ln2w, ln2b, K, Vc; LBGroup qkv, o, fc1, fc2; };
    std::vector<Layer> layers;
    cl_mem E16, E8, E4, ES, pos, lnfw, lnfb, x, a, qkvb, att, ff, pm, ps, po;

    OPT(const Prna& M, int qtype, bool kv_half) : kvh(kv_half) {
        qt = qtype;
        NL = (int)M.i("opt.n_layer"); D = (int)M.i("opt.n_embd"); NH = (int)M.i("opt.n_head"); HD = D / NH;
        FF = (int)M.i("opt.n_ff"); NCTX = (int)M.i("opt.n_ctx"); POFF = (int)M.i("opt.pos_offset");
        eps = (float)M.flts.at("opt.ln_eps");
        if (M.strs.at("opt.act") != "relu") die("only relu OPT models are supported");
        if (M.has("lm_head")) die("untied lm_head not supported yet");
        if (D % 32 || HD % 4) die("n_embd must be a multiple of 32 and head size a multiple of 4");
        Table tb = load_table(M, "tok_embd", qt);
        E16 = tb.E16; E8 = tb.E8; E4 = tb.E4; ES = tb.ES; head_bytes = tb.bytes; V = tb.V;
        const Tensor& pe = M.get("pos_embd", F16); pos = buf(pe.n * 2, pe.data);
        MAXT = std::min(NCTX, MAXT);
        layers.resize(NL);
        for (int i = 0; i < NL; i++) {
            auto& Ly = layers[i]; const std::string b = "blk." + std::to_string(i) + ".";
            Ly.ln1w = buf(M.vec<float>(b + "ln1.w", F32)); Ly.ln1b = buf(M.vec<float>(b + "ln1.b", F32));
            Ly.ln2w = buf(M.vec<float>(b + "ln2.w", F32)); Ly.ln2b = buf(M.vec<float>(b + "ln2.b", F32));
            Ly.qkv.load(M, {b + "q", b + "k", b + "v"}); Ly.o.load(M, {b + "o"});
            Ly.fc1.load(M, {b + "fc1"}); Ly.fc2.load(M, {b + "fc2"});
            if (Ly.qkv.din != D || Ly.fc1.din != D) die("unexpected layer shapes");
            lb_bytes += Ly.qkv.bytes + Ly.o.bytes + Ly.fc1.bytes + Ly.fc2.bytes;
            const size_t kvb = (size_t)NH * MAXT * HD * (kvh ? 2 : 4);
            Ly.K = buf(kvb); Ly.Vc = buf(kvb); kv_bytes += 2 * kvb;
        }
        lnfw = buf(M.vec<float>("ln_f.w", F32)); lnfb = buf(M.vec<float>("ln_f.b", F32));
        x = buf(D * 4); a = buf(D * 4); qkvb = buf(3 * D * 4); att = buf(D * 4); ff = buf((size_t)FF * 4);
        logits = buf((size_t)V * 4); nllb = buf((size_t)NCTX * 4); host_logits.resize(V);
        const size_t nchmax = (MAXT + 63) / 64;
        pm = buf(NH * nchmax * 4); ps = buf(NH * nchmax * 4); po = buf(NH * nchmax * HD * 4);
    }
    int launches() const override { return 1 + NL * 12 + 2; }
    std::string describe() const override {
        char s[256]; snprintf(s, sizeof s, "opt %d layers, d=%d, heads=%d, ff=%d, vocab=%d", NL, D, NH, FF, V); return s;
    }

    void attention(Layer& Ly, int p) {
        const int nch = p / 64 + 1;
        run(K_apart, (size_t)NH * nch * 64, 64, qkvb, Ly.K, Ly.Vc, pm, ps, po, p, D, HD, 1.0f / sqrtf((float)HD), nch);
        run(K_acomb, (size_t)NH * 64, 64, pm, ps, po, att, HD, nch);
    }
    void ln(cl_mem w, cl_mem b) { run(K_ln, 64, 64, x, w, b, a, D, eps); }      // a = layernorm(x)
    void run_head() { run(K_head, up(V, 32 * 4) / 32 / 4 * 256, 256, qt, E16, E8, E4, ES, a, logits, V, 0.0f); }

    // queue one token at position p (the KV cache holds positions 0..p-1): 12 GPU jobs per layer + 3
    void step(int token, int p) override {
        if (p >= MAXT) die("sequence longer than the context");
        run(K_embed, up(D, 64), 64, qt, E16, E8, E4, ES, pos, token, p + POFF, x);
        for (auto& Ly : layers) {
            ln(Ly.ln1w, Ly.ln1b);
            Ly.qkv(a, qkvb, 0);                               // qkv = [q|k|v](ln1(x)) + bias
            attention(Ly, p);
            Ly.o(att, x, 1);                                  // x += out_proj(att) + bias
            ln(Ly.ln2w, Ly.ln2b);
            Ly.fc1(a, ff, 2);                                 // ff = relu(fc1(ln2(x)) + bias)
            Ly.fc2(ff, x, 1);                                 // x += fc2(ff) + bias
        }
        ln(lnfw, lnfb);
        run_head();                                           // logits = head(ln_f(x))
    }
};

// ------------------------------------------------------------------ Gemma 4 model
// one row of a Q5_K table (ggml block_q5_K: half d, half dmin, 12 scale bytes, 32 high-bit bytes, 128 nibble bytes)
static void dequant_q5k(const uint8_t* b, int n, float* y, float mul) {
    auto scmin = [](int j, const uint8_t* q, int& sc, int& m) {
        if (j < 4) { sc = q[j] & 63; m = q[j + 4] & 63; }
        else { sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
    };
    for (int blk = 0; blk < n / 256; blk++, b += 176, y += 256) {
        const float d = h2f((uint16_t)(b[0] | b[1] << 8)) * mul, dmin = h2f((uint16_t)(b[2] | b[3] << 8)) * mul;
        const uint8_t *sc = b + 4, *qh = b + 16, *ql = b + 48;
        int is = 0; uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64, ql += 32, is += 2, u1 <<= 2, u2 <<= 2) {
            int s, m; scmin(is, sc, s, m); const float d1 = d * s, m1 = dmin * m;
            scmin(is + 1, sc, s, m); const float d2 = d * s, m2 = dmin * m;
            for (int l = 0; l < 32; l++) y[j + l] = d1 * ((ql[l] & 15) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; l++) y[j + 32 + l] = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
        }
    }
}

struct Gemma4 : Model {
    int NL, D, NH, FF, PD, W, first_shared = 0; float eps, cap, escale;
    struct Layer {
        int type, hd, ff, src; bool shared; float scalar;
        LBGroup qkv, o, gu, down, pg, pu;
        cl_mem an, pan, fn, pfn, ppn, qn, kn, K, Vc;
    };
    std::vector<Layer> layers;
    LBGroup pproj;
    cl_mem E16, E8, E4, ES, invS, invF, pnorm, onorm, x, a, tmp, qkvb, att, gub, ffb, plp, ple, plein, g1, g2, pm, ps, po;
    const uint8_t* ple_tab = nullptr; size_t ple_row = 0;
    static const int SLOTS = 64;                          // host / GPU slots for per-layer input rows
    std::vector<float> ple_host;
    int pending = 0;

    Gemma4(const Prna& M, int qtype, bool kv_half) {
        qt = qtype;
        NL = (int)M.i("gemma4.n_layer"); D = (int)M.i("gemma4.n_embd"); NH = (int)M.i("gemma4.n_head");
        FF = (int)M.i("gemma4.n_ff"); PD = (int)M.i("gemma4.ple_dim"); W = (int)M.i("gemma4.sliding_window");
        eps = (float)M.f("gemma4.rms_eps"); cap = (float)M.f("gemma4.softcap"); escale = (float)M.f("gemma4.embed_scale");
        if (M.strs.at("gemma4.ple_qtype") != "q5_k") die("per-layer table must be q5_k");
        const auto &ty = M.a("gemma4.layer_type"), &hds = M.a("gemma4.head_dim"), &srcs = M.a("gemma4.kv_src");
        Table tb = load_table(M, "tok_embd", qt);
        E16 = tb.E16; E8 = tb.E8; E4 = tb.E4; ES = tb.ES; head_bytes = tb.bytes; V = tb.V;
        const Tensor& pt = M.get("ple_table", U8);
        ple_tab = (const uint8_t*)pt.data; ple_row = (size_t)pt.dims[1];
        if ((int)pt.dims[0] != V || ple_row != (size_t)NL * PD / 256 * 176) die("bad per-layer table shape");
        invS = buf(M.vec<float>("rope.sliding", F32)); invF = buf(M.vec<float>("rope.full", F32));
        pnorm = buf(M.vec<float>("ple_proj_norm", F32)); onorm = buf(M.vec<float>("out_norm", F32));
        pproj.load(M, {"ple_proj"}); lb_bytes += pproj.bytes;
        if (pproj.din != D || pproj.dout != NL * PD) die("bad ple_proj shape");
        layers.resize(NL);
        int maxq = 0, maxff = 0, maxhd = 0;
        for (int i = 0; i < NL; i++) {
            Layer& L = layers[i]; const std::string b = "blk." + std::to_string(i) + ".";
            L.type = (int)ty[i]; L.hd = (int)hds[i]; L.src = (int)srcs[i]; L.shared = L.src != i;
            if (!L.shared) first_shared = i + 1;
            if (L.shared) L.qkv.load(M, {b + "q"}); else L.qkv.load(M, {b + "q", b + "k", b + "v"});
            L.o.load(M, {b + "o"}); L.gu.load(M, {b + "gate", b + "up"}); L.down.load(M, {b + "down"});
            L.pg.load(M, {b + "ple_gate"}); L.pu.load(M, {b + "ple_up"});
            L.ff = L.down.din;
            if (L.qkv.din != D || L.qkv.dout != NH * L.hd + (L.shared ? 0 : 2 * L.hd) || L.o.din != NH * L.hd ||
                L.gu.dout != 2 * L.ff || L.pg.dout != PD || L.pu.din != PD || L.hd % 64) die("unexpected shapes in " + b);
            lb_bytes += L.qkv.bytes + L.o.bytes + L.gu.bytes + L.down.bytes + L.pg.bytes + L.pu.bytes;
            L.an = buf(M.vec<float>(b + "attn_norm", F32)); L.pan = buf(M.vec<float>(b + "post_attn_norm", F32));
            L.fn = buf(M.vec<float>(b + "ffn_norm", F32)); L.pfn = buf(M.vec<float>(b + "post_ffn_norm", F32));
            L.ppn = buf(M.vec<float>(b + "post_ple_norm", F32)); L.qn = buf(M.vec<float>(b + "q_norm", F32));
            L.scalar = M.vec<float>(b + "scalar", F32)[0];
            if (!L.shared) {
                L.kn = buf(M.vec<float>(b + "k_norm", F32));
                const size_t kvb = (size_t)MAXT * L.hd * (kv_half ? 2 : 4);
                L.K = buf(kvb); L.Vc = buf(kvb); kv_bytes += 2 * kvb;
            }
            maxq = std::max(maxq, L.qkv.dout); maxff = std::max(maxff, L.ff); maxhd = std::max(maxhd, L.hd);
        }
        for (auto& L : layers) if (L.shared && layers[L.src].shared) die("KV source layer is itself shared");
        x = buf(D * 4); a = buf(D * 4); tmp = buf(D * 4); qkvb = buf((size_t)maxq * 4); att = buf((size_t)NH * maxhd * 4);
        gub = buf((size_t)2 * maxff * 4); ffb = buf((size_t)maxff * 4); plp = buf((size_t)NL * PD * 4);
        ple = buf((size_t)NL * PD * 4); plein = buf((size_t)SLOTS * NL * PD * 4); g1 = buf(PD * 4); g2 = buf(PD * 4);
        ple_host.resize((size_t)SLOTS * NL * PD);
        logits = buf((size_t)V * 4); nllb = buf((size_t)MAXT * 4); host_logits.resize(V);
        const size_t nchmax = (MAXT + 63) / 64 + 1;
        pm = buf(NH * nchmax * 4); ps = buf(NH * nchmax * 4); po = buf(NH * nchmax * maxhd * 4);
    }
    int launches() const override { return 6 + NL * 18; }
    std::string describe() const override {
        char s[256];
        snprintf(s, sizeof s, "gemma4 %d layers (%d with own KV), d=%d, heads=%d, ff=%d/%d, vocab=%d, window=%d", NL,
                 first_shared, D, NH, FF, layers.back().ff, V, W);
        return s;
    }
    void rmsnorm(cl_mem in, cl_mem w, cl_mem out) { run(K_rms, 64, 64, in, w, out, D, eps); }
    void rms_add(cl_mem y, cl_mem w, float s) { run(K_rmsadd, 64, 64, x, y, w, D, eps, s); }

    void attention(Layer& L, int p) {
        Layer& S = layers[L.src];
        const int lo = L.type == 0 ? std::max(0, p - W + 1) : 0, c0 = lo / 64, nch = p / 64 - c0 + 1;
        run(K_amq, (size_t)nch * 256, 256, qkvb, S.K, S.Vc, pm, ps, po, p, lo, c0, L.hd, NH, nch);
        run(K_acomb, (size_t)NH * 64, 64, pm, ps, po, att, L.hd, nch);
    }
    void step(int token, int p) override {
        if (p >= MAXT) die("sequence longer than the context");
        if (token < 0 || token >= V) die("token id out of range");
        const int slot = p % SLOTS, rows = NL * PD;
        float* hrow = &ple_host[(size_t)slot * rows];
        dequant_q5k(ple_tab + (size_t)token * ple_row, rows, hrow, sqrtf((float)PD));     // token part, * sqrt(256)
        CK(clEnqueueWriteBuffer(Q, plein, 0, (size_t)slot * rows * 4, (size_t)rows * 4, hrow, 0, nullptr, nullptr));
        run(K_embs, up(D, 64), 64, qt, E16, E8, E4, ES, token, escale, x);
        pproj(x, plp, 0);                                                                   // context part
        run(K_plemix, (size_t)NL * 64, 64, plp, pnorm, plein, slot * rows, ple, PD, 1.0f / sqrtf((float)D), eps);
        run(K_rms256, 256, 256, x, layers[0].an, a, D, eps);                              // a = attn_norm(x), layer 0
        for (int i = 0; i < NL; i++) {
            Layer& L = layers[i];
            cl_mem inv = L.type == 0 ? invS : invF;
            L.qkv(a, qkvb, 0);                                                              // [q | k | v]
            Layer& S = layers[L.src];                                                       // q/k norm + RoPE, K/V -> cache
            run(K_qkvp, (size_t)(NH + (L.shared ? 0 : 2)) * 64, 64, qkvb, L.qn, L.shared ? L.qn : L.kn, NH, L.hd,
                inv, p, eps, S.K, S.Vc);
            attention(L, p);
            L.o(att, tmp, 0);
            run(K_ran, 256, 256, x, tmp, L.pan, 1.0f, L.fn, a, D, eps, 1);                 // x += norm(attn); a = ffn_norm(x)
            L.gu(a, ffb, 3);                                                                // ffb = gelu(gate) * up
            L.down(ffb, tmp, 0);
            run(K_ran, 256, 256, x, tmp, L.pfn, 1.0f, L.pfn, a, D, eps, 0);                // x += norm(mlp)
            L.pg(x, g2, 4, ple, i * PD);                                                    // g2 = gelu(ple_gate(x)) * ple_i
            L.pu(g2, tmp, 0);
            cl_mem nextw = i + 1 < NL ? layers[i + 1].an : onorm;                          // x = (x + norm(.)) * scalar
            run(K_ran, 256, 256, x, tmp, L.ppn, L.scalar, nextw, a, D, eps, 1);            // a = next input norm
        }
        run_head_any(qt, E16, E8, E4, ES, a, logits, V, cap);                              // soft-capped
        if (++pending >= SLOTS / 2) { CK(clFinish(Q)); pending = 0; }   // host rows of a slot stay valid until used
    }
};

// ------------------------------------------------------------------ Qwen3 model
// pre-norm decoder: RMSNorm, q/k RMSNorm per head + RoPE (rotate-half), grouped-query attention (nkv KV heads),
// SwiGLU MLP, tied head. 13 GPU jobs per layer.
struct Qwen3 : Model {
    int NL, D, NH, NKV, HD, FF; float eps, scale;
    struct Layer { LBGroup qkv, o, gu, down; cl_mem an, fn, qn, kn, K, Vc; };
    std::vector<Layer> layers;
    cl_mem E16, E8, E4, ES, inv, onorm, x, a, qkvb, att, ffb, pm, ps, po;

    Qwen3(const Prna& M, int qtype, bool kv_half) {
        qt = qtype;
        NL = (int)M.i("qwen3.n_layer"); D = (int)M.i("qwen3.n_embd"); NH = (int)M.i("qwen3.n_head");
        NKV = (int)M.i("qwen3.n_kv_head"); HD = (int)M.i("qwen3.head_dim"); FF = (int)M.i("qwen3.n_ff");
        eps = (float)M.f("qwen3.rms_eps"); scale = 1.0f / sqrtf((float)HD);
        if (NH % NKV || NH / NKV > 8 || HD > 512 || HD % 64) die("unsupported Qwen3 head layout");
        Table tb = load_table(M, "tok_embd", qt);
        E16 = tb.E16; E8 = tb.E8; E4 = tb.E4; ES = tb.ES; head_bytes = tb.bytes; V = tb.V;
        inv = buf(M.vec<float>("rope.inv", F32)); onorm = buf(M.vec<float>("out_norm", F32));
        layers.resize(NL);
        for (int i = 0; i < NL; i++) {
            Layer& L = layers[i]; const std::string b = "blk." + std::to_string(i) + ".";
            L.qkv.load(M, {b + "q", b + "k", b + "v"}); L.o.load(M, {b + "o"});
            L.gu.load(M, {b + "gate", b + "up"}); L.down.load(M, {b + "down"});
            if (L.qkv.din != D || L.qkv.dout != (NH + 2 * NKV) * HD || L.o.din != NH * HD || L.gu.dout != 2 * FF ||
                L.down.din != FF || L.down.dout != D) die("unexpected shapes in " + b);
            lb_bytes += L.qkv.bytes + L.o.bytes + L.gu.bytes + L.down.bytes;
            L.an = buf(M.vec<float>(b + "attn_norm", F32)); L.fn = buf(M.vec<float>(b + "ffn_norm", F32));
            L.qn = buf(M.vec<float>(b + "q_norm", F32)); L.kn = buf(M.vec<float>(b + "k_norm", F32));
            const size_t kvb = (size_t)NKV * MAXT * HD * (kv_half ? 2 : 4);
            L.K = buf(kvb); L.Vc = buf(kvb); kv_bytes += 2 * kvb;
        }
        x = buf(D * 4); a = buf(D * 4); qkvb = buf((size_t)(NH + 2 * NKV) * HD * 4); att = buf((size_t)NH * HD * 4);
        ffb = buf((size_t)FF * 4);
        logits = buf((size_t)V * 4); nllb = buf((size_t)MAXT * 4); host_logits.resize(V);
        const size_t nchmax = (MAXT + 63) / 64;
        pm = buf(NH * nchmax * 4); ps = buf(NH * nchmax * 4); po = buf(NH * nchmax * HD * 4);
    }
    int launches() const override { return 3 + NL * 13; }
    // positions 0..p of every head -> att. Work split: tpw tiles of 64 positions per workgroup, about 4 workgroups
    // per compute unit (PURANA_TPW overrides), then the chunk partials are merged.
    void attention(Layer& L, int p) {
        const int ntiles = p / 64 + 1;
        static const int tpw_env = getenv("PURANA_TPW") ? atoi(getenv("PURANA_TPW")) : 0;
        const int tpw = tpw_env > 0 ? tpw_env : std::max(1, (int)((ntiles * NKV + 4 * NCU - 1) / (4 * NCU)));
        const int nch = (ntiles + tpw - 1) / tpw;
        run(K_agt, (size_t)NKV * nch * 256, 256, qkvb, L.K, L.Vc, pm, ps, po, p, nch, tpw, scale);
        run(K_acomb, (size_t)NH * 64, 64, pm, ps, po, att, HD, nch);
    }
    std::string describe() const override {
        char s[256];
        snprintf(s, sizeof s, "qwen3 %d layers, d=%d, heads=%d (kv %d) x %d, ff=%d, vocab=%d", NL, D, NH, NKV, HD, FF, V);
        return s;
    }
    void step(int token, int p) override {
        if (p >= MAXT) die("sequence longer than the context");
        if (token < 0 || token >= V) die("token id out of range");
        run(K_embs, up(D, 64), 64, qt, E16, E8, E4, ES, token, 1.0f, x);
        run(K_rms256, 256, 256, x, layers[0].an, a, D, eps);
        for (int i = 0; i < NL; i++) {
            Layer& L = layers[i];
            L.qkv(a, qkvb, 0);
            run(K_qkvg, (size_t)(NH + 2 * NKV) * 64, 64, qkvb, L.qn, L.kn, NH, NKV, HD, inv, p, eps, L.K, L.Vc);
            attention(L, p);
            L.o(att, x, 1);                                                                 // x += o(att)
            run(K_rms256, 256, 256, x, L.fn, a, D, eps);
            L.gu(a, ffb, 5);                                                                // silu(gate) * up
            L.down(ffb, x, 1);                                                              // x += down(.)
            run(K_rms256, 256, 256, x, i + 1 < NL ? layers[i + 1].an : onorm, a, D, eps);
        }
        run_head_any(qt, E16, E8, E4, ES, a, logits, V, 0.0f);
    }
};

// ------------------------------------------------------------------ CPU backend (gemma4): AVX2 + FMA + F16C, thread pool
// Same model file and maths as the GPU path. LittleBit signs stay packed: 8 bits select 8 sign masks from a table,
// one XOR + ADD per 8 values. Head / embedding q4, q8 or f16 as on the GPU; KV cache fp16.
#pragma GCC push_options
#pragma GCC target("avx2,fma,f16c")
#define CPU_FN

struct Pool {                       // fork-join pool: workers spin briefly, then yield, then sleep
    int n = 1; std::vector<std::thread> th;
    std::atomic<uint32_t> gen{0}; std::atomic<int> left{0}; std::atomic<bool> quit{false};
    std::function<void(int, int)> fn; int N = 0;
    explicit Pool(int nt) : n(std::max(1, nt)) { for (int i = 1; i < n; i++) th.emplace_back([this, i] { work(i); }); }
    ~Pool() { quit = true; gen.fetch_add(1); for (auto& t : th) t.join(); }
    void slice(int i) {
        const int a = (int)((int64_t)N * i / n), b = (int)((int64_t)N * (i + 1) / n);
        if (a < b) fn(a, b);
    }
    void work(int i) {
        uint32_t seen = 0;
        while (true) {
            uint32_t g; long spins = 0;
            while ((g = gen.load(std::memory_order_acquire)) == seen) {
                if (++spins < 50000) _mm_pause(); else if (spins < 200000) std::this_thread::yield(); else Sleep(1);
            }
            seen = g;
            if (quit.load()) return;
            slice(i);
            left.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
    template <class F> void run(int N_, F&& f) {          // f(begin, end) over [0, N_), split evenly
        if (n == 1 || N_ < 2) { if (N_ > 0) f(0, N_); return; }
        fn = f; N = N_; left.store(n - 1, std::memory_order_relaxed);
        gen.fetch_add(1, std::memory_order_release);
        slice(0);
        while (left.load(std::memory_order_acquire) != 0) _mm_pause();
    }
};

alignas(32) static uint32_t SGN_TAB[256][8];          // lane i: bit i set -> +1 (keep), clear -> -1 (flip sign bit)
static void init_sgn_tab() { for (int b = 0; b < 256; b++) for (int i = 0; i < 8; i++) SGN_TAB[b][i] = ((b >> i) & 1) ? 0u : 0x80000000u; }
CPU_FN static inline __m256 sgn8(uint32_t byte) { return _mm256_castsi256_ps(_mm256_load_si256((const __m256i*)SGN_TAB[byte])); }
CPU_FN static inline float hsum8(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_shuffle_ps(a, a, 1));
    return _mm_cvtss_f32(a);
}
// acc += sum_b sign(bit b of w) * v[b], b = 0..31
CPU_FN static inline __m256 sacc32(__m256 acc, uint32_t w, const float* v) {
    acc = _mm256_add_ps(acc, _mm256_xor_ps(_mm256_loadu_ps(v), sgn8(w & 255)));
    acc = _mm256_add_ps(acc, _mm256_xor_ps(_mm256_loadu_ps(v + 8), sgn8((w >> 8) & 255)));
    acc = _mm256_add_ps(acc, _mm256_xor_ps(_mm256_loadu_ps(v + 16), sgn8((w >> 16) & 255)));
    return _mm256_add_ps(acc, _mm256_xor_ps(_mm256_loadu_ps(v + 24), sgn8(w >> 24)));
}
// [sum(v0), ..., sum(v7)]
CPU_FN static inline __m256 hsum8x8(const __m256* v) {
    const __m256 t0 = _mm256_hadd_ps(_mm256_hadd_ps(v[0], v[1]), _mm256_hadd_ps(v[2], v[3]));
    const __m256 t1 = _mm256_hadd_ps(_mm256_hadd_ps(v[4], v[5]), _mm256_hadd_ps(v[6], v[7]));
    return _mm256_add_ps(_mm256_permute2f128_ps(t0, t1, 0x20), _mm256_permute2f128_ps(t0, t1, 0x31));
}
static inline float gelu_cpu(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))); }

// several LittleBit linears that read the same input; weights read straight from the mapped file
struct CpuLB {
    struct Path { const uint32_t *V, *UT; const float *h, *g, *l; int r, nwin, nwr, toff; };
    struct Mod { int p0, np, dout, ooff; };
    std::vector<Path> P; std::vector<Mod> Mo; std::vector<std::pair<int, int>> rows;
    std::vector<float> t;
    int din = 0, dout = 0; size_t bytes = 0;
    void load(const Prna& M, const std::vector<std::string>& names) {
        int toff = 0;
        for (auto& nm_ : names) {
            Mod mo{(int)P.size(), 0, -1, dout};
            for (int p = 0; M.has(nm_ + ".p" + std::to_string(p) + ".Vp"); p++) {
                const std::string pre = nm_ + ".p" + std::to_string(p) + ".";
                const Tensor& V = M.get(pre + "Vp", U32); const Tensor& Ut = M.get(pre + "UpT", U32);
                const Tensor &h = M.get(pre + "h", F32), &g = M.get(pre + "g", F32), &l = M.get(pre + "l", F32);
                Path c{(const uint32_t*)V.data, (const uint32_t*)Ut.data, (const float*)h.data, (const float*)g.data,
                       (const float*)l.data, (int)l.n, (int)V.dims[1], (int)Ut.dims[0], toff};
                if ((int)V.dims[0] != c.r || c.nwin * 32 != (int)g.n || (int)Ut.dims[1] != (int)h.n || c.nwr != (c.r + 31) / 32)
                    die(nm_ + ": bad shapes");
                if (din && (int)g.n != din) die(nm_ + ": modules in a group must share the input size");
                din = (int)g.n; mo.dout = (int)h.n;
                for (int k = 0; k < c.r; k++) rows.push_back({(int)P.size(), k});
                P.push_back(c); mo.np++; toff += c.nwr * 32;
                bytes += (V.n + Ut.n) * 4 + 4 * (h.n + g.n + l.n);
            }
            if (mo.dout < 0) die("missing LittleBit layer " + nm_);
            Mo.push_back(mo); dout += mo.dout;
        }
        t.assign(toff, 0.0f);                       // slots past each path's rank stay 0 (pad bits are +1)
    }
    CPU_FN float out_one(const Mod& mo, int li) const {
        float r = 0.0f;
        for (int p = mo.p0; p < mo.p0 + mo.np; p++) {
            const Path& c = P[p];
            __m256 acc = _mm256_setzero_ps();
            for (int w = 0; w < c.nwr; w++) acc = sacc32(acc, c.UT[(size_t)w * mo.dout + li], t.data() + c.toff + w * 32);
            r += c.h[li] * hsum8(acc);
        }
        return r;
    }
    CPU_FN __m256 out8(const Mod& mo, int li) const {         // outputs li .. li+7 of one module
        __m256 r = _mm256_setzero_ps();
        for (int p = mo.p0; p < mo.p0 + mo.np; p++) {
            const Path& c = P[p];
            __m256 acc[8];
            for (int k = 0; k < 8; k++) acc[k] = _mm256_setzero_ps();
            for (int w = 0; w < c.nwr; w++) {
                const uint32_t* wp = c.UT + (size_t)w * mo.dout + li; const float* tt = t.data() + c.toff + w * 32;
                for (int k = 0; k < 8; k++) acc[k] = sacc32(acc[k], wp[k], tt);
            }
            r = _mm256_fmadd_ps(_mm256_loadu_ps(c.h + li), hsum8x8(acc), r);
        }
        return r;
    }
    // mode 0: y[i] = out   3: y[i] = gelu(gate_i) * up_i (2 modules)   4: y[i] = gelu(out_i) * aux[i]
    CPU_FN void operator()(Pool& pool, const float* x, float* y, int mode = 0, const float* aux = nullptr) {
        pool.run((int)rows.size(), [&](int a, int b) {
            for (int idx = a; idx < b; idx++) {
                const Path& c = P[rows[idx].first]; const int k = rows[idx].second;
                const uint32_t* vr = c.V + (size_t)k * c.nwin;
                __m256 acc = _mm256_setzero_ps();
                for (int w = 0; w < c.nwin; w++) {
                    const uint32_t word = vr[w]; const float* xb = x + w * 32; const float* gb = c.g + w * 32;
                    for (int q = 0; q < 4; q++)
                        acc = _mm256_add_ps(acc, _mm256_xor_ps(_mm256_mul_ps(_mm256_loadu_ps(xb + 8 * q), _mm256_loadu_ps(gb + 8 * q)),
                                                               sgn8((word >> (8 * q)) & 255)));
                }
                t[c.toff + k] = hsum8(acc) * c.l[k];
            }
        });
        const int n = mode == 3 ? Mo[0].dout : dout;
        pool.run((n + 7) / 8, [&](int a, int b) {
            alignas(32) float v8[8], u8[8];
            for (int blk = a; blk < b; blk++) {
                const int i0 = blk * 8;
                int m = 0; while (i0 >= Mo[m].ooff + Mo[m].dout) m++;
                const int li = i0 - Mo[m].ooff;
                if (li + 8 <= Mo[m].dout && i0 + 8 <= n) {           // 8 outputs of one module at once
                    _mm256_store_ps(v8, out8(Mo[mode == 3 ? 0 : m], li));
                    if (mode == 3) { _mm256_store_ps(u8, out8(Mo[1], li)); for (int k = 0; k < 8; k++) y[i0 + k] = gelu_cpu(v8[k]) * u8[k]; }
                    else if (mode == 4) for (int k = 0; k < 8; k++) y[i0 + k] = gelu_cpu(v8[k]) * aux[i0 + k];
                    else _mm256_storeu_ps(y + i0, _mm256_load_ps(v8));
                    continue;
                }
                for (int i = i0; i < std::min(n, i0 + 8); i++) {     // odd sizes / module boundaries
                    if (mode == 3) { y[i] = gelu_cpu(out_one(Mo[0], i)) * out_one(Mo[1], i); continue; }
                    int mm = 0; while (i >= Mo[mm].ooff + Mo[mm].dout) mm++;
                    const float v = out_one(Mo[mm], i - Mo[mm].ooff);
                    y[i] = mode == 4 ? gelu_cpu(v) * aux[i] : v;
                }
            }
        });
    }
};

struct Gemma4CPU : Model {
    int NL, D, NH, FF, PD, W, first_shared = 0, nth; float eps, cap, escale;
    struct Layer {
        int type, hd, ff, src; bool shared; float scalar;
        CpuLB qkv, o, gu, down, pg, pu;
        const float *an, *pan, *fn, *pfn, *ppn, *qn, *kn = nullptr;
        std::vector<uint16_t> K, Vc;
    };
    std::vector<Layer> layers;
    CpuLB pproj;
    const float *invS, *invF, *pnorm, *onorm;
    const uint16_t* E16 = nullptr; HostTable HT;
    const uint8_t* ple_tab = nullptr; size_t ple_row = 0;
    std::vector<float> x, a, tmp, qkvb, att, ffb, plp, ple, plerow, g2, xsum;
    std::vector<float> pm, ps, po;                    // attention partials per chunk
    std::vector<float> rcS, rsS, rcF, rsF;            // RoPE cos / sin of this position (sliding, full)
    Pool pool;
    double prof[10] = {0}; long prof_n = 0; bool do_prof = getenv("PURANA_CPU_PROF") != nullptr;
    static double tnow() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    ~Gemma4CPU() {
        if (!do_prof || !prof_n) return;
        const char* nm[10] = {"embed + per-layer input", "norms + rope + kv", "LB q(kv)", "attention", "LB o", "LB gate+up+GeGLU",
                              "LB down", "LB per-layer gate/up", "head + softcap", "other"};
        double tot = 0; for (double v : prof) tot += v;
        printf("CPU profile over %ld tokens (ms/token):\n", prof_n);
        for (int i = 0; i < 10; i++) printf("  %-26s %7.3f\n", nm[i], prof[i] / prof_n * 1000);
        printf("  %-26s %7.3f\n", "total", tot / prof_n * 1000);
    }

    Gemma4CPU(const Prna& M, int qtype, int threads) : nth(threads), pool(threads) {
        qt = qtype; init_sgn_tab();
        NL = (int)M.i("gemma4.n_layer"); D = (int)M.i("gemma4.n_embd"); NH = (int)M.i("gemma4.n_head");
        FF = (int)M.i("gemma4.n_ff"); PD = (int)M.i("gemma4.ple_dim"); W = (int)M.i("gemma4.sliding_window");
        eps = (float)M.f("gemma4.rms_eps"); cap = (float)M.f("gemma4.softcap"); escale = (float)M.f("gemma4.embed_scale");
        if (NH > 8) die("cpu: at most 8 query heads per KV head");
        if (M.strs.at("gemma4.ple_qtype") != "q5_k") die("per-layer table must be q5_k");
        const auto &ty = M.a("gemma4.layer_type"), &hds = M.a("gemma4.head_dim"), &srcs = M.a("gemma4.kv_src");
        const Tensor& te = M.get("tok_embd", F16); V = (int)te.dims[0];
        if ((int)te.dims[1] != D || D % 32) die("bad tok_embd shape");
        if (qt == 0) { E16 = (const uint16_t*)te.data; head_bytes = te.n * 2; }
        else { quantize_table(te, qt, HT); head_bytes = HT.sc.size() * 2 + (qt == 1 ? HT.q8.size() : HT.q4.size()); }
        const Tensor& pt = M.get("ple_table", U8);
        ple_tab = (const uint8_t*)pt.data; ple_row = (size_t)pt.dims[1];
        if ((int)pt.dims[0] != V || ple_row != (size_t)NL * PD / 256 * 176) die("bad per-layer table shape");
        invS = (const float*)M.get("rope.sliding", F32).data; invF = (const float*)M.get("rope.full", F32).data;
        pnorm = (const float*)M.get("ple_proj_norm", F32).data; onorm = (const float*)M.get("out_norm", F32).data;
        pproj.load(M, {"ple_proj"}); lb_bytes += pproj.bytes;
        layers.resize(NL);
        int maxq = 0, maxff = 0, maxhd = 0;
        for (int i = 0; i < NL; i++) {
            Layer& L = layers[i]; const std::string b = "blk." + std::to_string(i) + ".";
            L.type = (int)ty[i]; L.hd = (int)hds[i]; L.src = (int)srcs[i]; L.shared = L.src != i;
            if (!L.shared) first_shared = i + 1;
            if (L.shared) L.qkv.load(M, {b + "q"}); else L.qkv.load(M, {b + "q", b + "k", b + "v"});
            L.o.load(M, {b + "o"}); L.gu.load(M, {b + "gate", b + "up"}); L.down.load(M, {b + "down"});
            L.pg.load(M, {b + "ple_gate"}); L.pu.load(M, {b + "ple_up"});
            L.ff = L.down.din;
            if (L.qkv.din != D || L.qkv.dout != NH * L.hd + (L.shared ? 0 : 2 * L.hd) || L.o.din != NH * L.hd ||
                L.gu.dout != 2 * L.ff || L.pg.dout != PD || L.pu.din != PD || L.hd % 32) die("unexpected shapes in " + b);
            lb_bytes += L.qkv.bytes + L.o.bytes + L.gu.bytes + L.down.bytes + L.pg.bytes + L.pu.bytes;
            auto f = [&](const char* n) { return (const float*)M.get(b + n, F32).data; };
            L.an = f("attn_norm"); L.pan = f("post_attn_norm"); L.fn = f("ffn_norm"); L.pfn = f("post_ffn_norm");
            L.ppn = f("post_ple_norm"); L.qn = f("q_norm"); L.scalar = f("scalar")[0];
            if (!L.shared) {
                L.kn = f("k_norm");
                L.K.assign((size_t)MAXT * L.hd, 0); L.Vc.assign((size_t)MAXT * L.hd, 0); kv_bytes += 4 * (size_t)MAXT * L.hd;
            }
            maxq = std::max(maxq, L.qkv.dout); maxff = std::max(maxff, L.ff); maxhd = std::max(maxhd, L.hd);
        }
        x.resize(D); a.resize(D); tmp.resize(D); qkvb.resize(maxq); att.resize((size_t)NH * maxhd); ffb.resize(maxff);
        plp.resize((size_t)NL * PD); ple.resize((size_t)NL * PD); plerow.resize((size_t)NL * PD); g2.resize(PD);
        xsum.resize(D / 32); host_logits.resize(V);
        rcS.resize(M.get("rope.sliding", F32).n); rsS.resize(rcS.size()); rcF.resize(M.get("rope.full", F32).n); rsF.resize(rcF.size());
        pm.resize((size_t)nth * 8); ps.resize((size_t)nth * 8); po.resize((size_t)nth * 8 * maxhd);
    }
    int launches() const override { return 0; }
    std::string describe() const override {
        char s[256];
        snprintf(s, sizeof s, "gemma4 %d layers (%d with own KV), d=%d, heads=%d, ff=%d/%d, vocab=%d, window=%d [CPU]", NL,
                 first_shared, D, NH, FF, layers.back().ff, V, W);
        return s;
    }
    const float* read_logits() override { return host_logits.data(); }

    CPU_FN static float rms_inv(const float* v, int n, float e) {
        __m256 s = _mm256_setzero_ps();
        for (int i = 0; i < n; i += 8) { const __m256 t = _mm256_loadu_ps(v + i); s = _mm256_fmadd_ps(t, t, s); }
        return 1.0f / sqrtf(hsum8(s) / n + e);
    }
    void rmsnorm(const float* in, const float* w, float* out) { const float r = rms_inv(in, D, eps); for (int i = 0; i < D; i++) out[i] = in[i] * r * w[i]; }
    // x = (x + rmsnorm(y) * w) * s
    void rms_add(const float* y, const float* w, float s) { const float r = rms_inv(y, D, eps); for (int i = 0; i < D; i++) x[i] = (x[i] + y[i] * r * w[i]) * s; }

    // one head row: rmsnorm (* w), RoPE (rotate half) with this position's cos / sin
    void norm_rope(float* v, int hd, const float* w, const float* rc, const float* rs, bool rope) {
        const float r = rms_inv(v, hd, eps); const int h2 = hd / 2;
        for (int d = 0; d < h2; d++) {
            float p = v[d] * r, q = v[d + h2] * r;
            if (w) { p *= w[d]; q *= w[d + h2]; }
            if (rope) { const float c = rc[d], s = rs[d]; const float p2 = p * c - q * s, q2 = q * c + p * s; p = p2; q = q2; }
            v[d] = p; v[d + h2] = q;
        }
    }
    CPU_FN static void store_half(uint16_t* dst, const float* src, int n) {
        for (int i = 0; i < n; i += 8) _mm_storeu_si128((__m128i*)(dst + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
    }

    // attention of NH query heads on one KV head over positions [lo, p], split into chunks over the threads
    CPU_FN void attention(Layer& L, int p) {
        Layer& S = layers[L.src];
        const int hd = L.hd, lo = L.type == 0 ? std::max(0, p - W + 1) : 0, n = p - lo + 1;
        const int T = std::max(1, std::min(nth, n / 16));
        const float* q = qkvb.data();
        const uint16_t *Kc = S.K.data(), *Vc = S.Vc.data();
        pool.run(T, [&](int ca, int cb) {
            std::vector<float> sc;
            for (int ci = ca; ci < cb; ci++) {
                const int s0 = lo + (int)((int64_t)n * ci / T), s1 = lo + (int)((int64_t)n * (ci + 1) / T), len = s1 - s0;
                sc.assign((size_t)8 * len, 0.0f);
                for (int s = s0; s < s1; s++) {
                    __m256 acc[8];
                    for (int h = 0; h < NH; h++) acc[h] = _mm256_setzero_ps();
                    const uint16_t* kr = Kc + (size_t)s * hd;
                    for (int d = 0; d < hd; d += 8) {
                        const __m256 k = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(kr + d)));
                        for (int h = 0; h < NH; h++) acc[h] = _mm256_fmadd_ps(_mm256_loadu_ps(q + h * hd + d), k, acc[h]);
                    }
                    for (int h = 0; h < NH; h++) sc[(size_t)h * len + (s - s0)] = hsum8(acc[h]);
                }
                float* o = &po[(size_t)ci * 8 * hd];
                for (int h = 0; h < NH; h++) {
                    float m = -1e30f, sum = 0.0f; float* e = &sc[(size_t)h * len];
                    for (int j = 0; j < len; j++) m = std::max(m, e[j]);
                    for (int j = 0; j < len; j++) { e[j] = expf(e[j] - m); sum += e[j]; }
                    pm[ci * 8 + h] = m; ps[ci * 8 + h] = sum;
                }
                for (int d = 0; d < hd; d += 8) {              // 8 dims at a time, all heads in registers
                    __m256 acc[8];
                    for (int h = 0; h < NH; h++) acc[h] = _mm256_setzero_ps();
                    for (int s = s0; s < s1; s++) {
                        const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(Vc + (size_t)s * hd + d)));
                        for (int h = 0; h < NH; h++) acc[h] = _mm256_fmadd_ps(_mm256_set1_ps(sc[(size_t)h * len + (s - s0)]), v, acc[h]);
                    }
                    for (int h = 0; h < NH; h++) _mm256_storeu_ps(o + h * hd + d, acc[h]);
                }
            }
        });
        for (int h = 0; h < NH; h++) {                       // merge the chunks
            float M = -1e30f;
            for (int ci = 0; ci < T; ci++) M = std::max(M, pm[ci * 8 + h]);
            float den = 0.0f;
            for (int ci = 0; ci < T; ci++) den += expf(pm[ci * 8 + h] - M) * ps[ci * 8 + h];
            float* out = &att[(size_t)h * hd];
            for (int d = 0; d < hd; d++) out[d] = 0.0f;
            for (int ci = 0; ci < T; ci++) {
                const float f = expf(pm[ci * 8 + h] - M) / den; const float* o = &po[((size_t)ci * 8 + h) * hd];
                for (int d = 0; d < hd; d++) out[d] += f * o[d];
            }
        }
    }

    CPU_FN float head_row(int row) const {
        const int nb = D / 32; const float* xv = a.data();
        if (qt == 0) {
            const uint16_t* r = E16 + (size_t)row * D; __m256 acc = _mm256_setzero_ps();
            for (int j = 0; j < D; j += 8) acc = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(r + j))), _mm256_loadu_ps(xv + j), acc);
            return hsum8(acc);
        }
        const uint16_t* sc = HT.sc.data() + (size_t)row * nb;
        __m256 acc = _mm256_setzero_ps(); float corr = 0.0f;
        if (qt == 1) {
            const int8_t* r = HT.q8.data() + (size_t)row * D;
            for (int b = 0; b < nb; b++) {
                const __m128i v0 = _mm_loadu_si128((const __m128i*)(r + b * 32)), v1 = _mm_loadu_si128((const __m128i*)(r + b * 32 + 16));
                const float* xb = xv + b * 32;
                __m256 d = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v0)), _mm256_loadu_ps(xb));
                d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v0, 8))), _mm256_loadu_ps(xb + 8), d);
                d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v1)), _mm256_loadu_ps(xb + 16), d);
                d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(v1, 8))), _mm256_loadu_ps(xb + 24), d);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(sc[b])), d, acc);
            }
            return hsum8(acc);
        }
        const uint8_t* r = HT.q4.data() + (size_t)row * (D / 2);
        const __m128i m4 = _mm_set1_epi8(15);
        for (int b = 0; b < nb; b++) {                       // sum (n - 8) x = sum n x - 8 sum x
            const __m128i v = _mm_loadu_si128((const __m128i*)(r + b * 16));
            const __m128i lo = _mm_and_si128(v, m4), hi = _mm_and_si128(_mm_srli_epi16(v, 4), m4);
            const float* xb = xv + b * 32;
            __m256 d = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), _mm256_loadu_ps(xb));
            d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), _mm256_loadu_ps(xb + 8), d);
            d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), _mm256_loadu_ps(xb + 16), d);
            d = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), _mm256_loadu_ps(xb + 24), d);
            const float s = _cvtsh_ss(sc[b]);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(s), d, acc); corr += s * xsum[b];
        }
        return hsum8(acc) - 8.0f * corr;
    }
    CPU_FN void embed(int token) {
        if (qt == 0) { for (int i = 0; i < D; i++) x[i] = h2f(E16[(size_t)token * D + i]) * escale; return; }
        const int nb = D / 32;
        for (int b = 0; b < nb; b++) {
            const float s = _cvtsh_ss(HT.sc[(size_t)token * nb + b]);
            for (int j = 0; j < 32; j++) {
                float e;
                if (qt == 1) e = HT.q8[(size_t)token * D + b * 32 + j] * s;
                else { const uint8_t q = HT.q4[(size_t)token * (D / 2) + b * 16 + (j & 15)]; e = ((float)(j < 16 ? (q & 15) : (q >> 4)) - 8.0f) * s; }
                x[b * 32 + j] = e * escale;
            }
        }
    }

    void step(int token, int p) override {
        if (p >= MAXT) die("sequence longer than the context");
        if (token < 0 || token >= V) die("token id out of range");
        const int rows = NL * PD;
        double tt = do_prof ? tnow() : 0;
        auto mark = [&](int k) { if (do_prof) { const double t2 = tnow(); prof[k] += t2 - tt; tt = t2; } };
        dequant_q5k(ple_tab + (size_t)token * ple_row, rows, plerow.data(), sqrtf((float)PD));
        embed(token);
        for (size_t d = 0; d < rcS.size(); d++) { const float ang = (float)p * invS[d]; rcS[d] = cosf(ang); rsS[d] = sinf(ang); }
        for (size_t d = 0; d < rcF.size(); d++) { const float ang = (float)p * invF[d]; rcF[d] = cosf(ang); rsF[d] = sinf(ang); }
        pproj(pool, x.data(), plp.data());
        const float sproj = 1.0f / sqrtf((float)D);
        for (int l = 0; l < NL; l++) {                       // per-layer inputs
            float* v = &plp[(size_t)l * PD]; float s = 0.0f;
            for (int i = 0; i < PD; i++) { const float t = v[i] * sproj; s += t * t; }
            const float r = 1.0f / sqrtf(s / PD + eps);
            for (int i = 0; i < PD; i++) ple[(size_t)l * PD + i] = (v[i] * sproj * r * pnorm[i] + plerow[(size_t)l * PD + i]) * 0.7071067811865476f;
        }
        for (int i = 0; i < NL; i++) {
            Layer& L = layers[i];
            const float* rc = L.type == 0 ? rcS.data() : rcF.data(); const float* rs = L.type == 0 ? rsS.data() : rsF.data();
            const int qd = NH * L.hd;
            if (i == 0) mark(0);
            rmsnorm(x.data(), L.an, a.data()); mark(1);
            L.qkv(pool, a.data(), qkvb.data()); mark(2);
            for (int h = 0; h < NH; h++) norm_rope(&qkvb[(size_t)h * L.hd], L.hd, L.qn, rc, rs, true);
            if (!L.shared) {
                norm_rope(&qkvb[qd], L.hd, L.kn, rc, rs, true);
                norm_rope(&qkvb[qd + L.hd], L.hd, nullptr, rc, rs, false);
                store_half(&L.K[(size_t)p * L.hd], &qkvb[qd], L.hd);
                store_half(&L.Vc[(size_t)p * L.hd], &qkvb[qd + L.hd], L.hd);
            }
            mark(1);
            attention(L, p); mark(3);
            L.o(pool, att.data(), tmp.data()); mark(4);
            rms_add(tmp.data(), L.pan, 1.0f);
            rmsnorm(x.data(), L.fn, a.data()); mark(1);
            L.gu(pool, a.data(), ffb.data(), 3); mark(5);
            L.down(pool, ffb.data(), tmp.data()); mark(6);
            rms_add(tmp.data(), L.pfn, 1.0f); mark(1);
            L.pg(pool, x.data(), g2.data(), 4, &ple[(size_t)i * PD]);
            L.pu(pool, g2.data(), tmp.data()); mark(7);
            rms_add(tmp.data(), L.ppn, L.scalar); mark(1);
        }
        rmsnorm(x.data(), onorm, a.data());
        for (int b = 0; b < D / 32; b++) { float s = 0.0f; for (int j = 0; j < 32; j++) s += a[b * 32 + j]; xsum[b] = s; }
        pool.run(V, [&](int r0, int r1) {
            for (int r = r0; r < r1; r++) host_logits[r] = tanhf(head_row(r) / cap) * cap;
        });
        mark(8); if (do_prof) prof_n++;
    }
};

#pragma GCC pop_options

// ------------------------------------------------------------------ byte-level BPE tokenizer (GPT-2 style)
// Token byte strings and the merge table come from the .prna file. Checked with --tok-test.
struct Tok {
    int bos = -1, eos = -1; bool ok = false;
    virtual ~Tok() {}
    virtual std::vector<int> encode(const std::string& s) const = 0;
    virtual std::string decode(int t) const = 0;
};

struct Tokenizer : Tok {
    std::vector<std::string> tok; std::unordered_map<std::string, int> id;
    std::unordered_map<uint64_t, int> rank;               // (left id, right id) -> merge rank
    static uint64_t key(int a, int b) { return (uint64_t)(uint32_t)a << 32 | (uint32_t)b; }

    explicit Tokenizer(const Prna& M) {
        if (!M.has("tokenizer.bytes")) return;
        const Tensor& by = M.get("tokenizer.bytes", U8); const Tensor& of = M.get("tokenizer.offsets", U32);
        const uint32_t* o = (const uint32_t*)of.data;
        for (size_t i = 0; i + 1 < of.n; i++) {
            tok.emplace_back(by.data + o[i], o[i + 1] - o[i]);
            if (!tok.back().empty() && !id.count(tok.back())) id[tok.back()] = (int)i;
        }
        bos = (int)M.ints.at("tokenizer.bos_id"); eos = (int)M.ints.at("tokenizer.eos_id"); ok = true;
        qwen = M.strs.count("tokenizer.pre") && M.strs.at("tokenizer.pre") == "qwen2";
        for (const char* s : {"<s>", "</s>", "<pad>", "<unk>"}) id.erase(s);   // never produced from text
        if (M.has("tokenizer.merges")) {
            const Tensor& mt = M.get("tokenizer.merges", I32); const int32_t* mp = (const int32_t*)mt.data;
            for (size_t r = 0; r < mt.n / 2; r++) rank[key(mp[2 * r], mp[2 * r + 1])] = (int)r;
        }
    }
    std::string decode(int t) const override { return t >= 0 && t < (int)tok.size() ? tok[t] : std::string(); }

    // GPT-2 pre-tokenizer: 's 't 're 've 'm 'll 'd | ?letters | ?digits | ?other | whitespace runs
    // non-ASCII UTF-8 bytes count as letters (approximation of \p{L}; exact for ASCII text)
    static int cls(unsigned char c) {
        if (c >= 0x80 || isalpha(c)) return 1;
        if (isdigit(c)) return 2;
        if (isspace(c)) return 3;
        return 4;
    }
    static std::vector<std::string> pretok(const std::string& s) {
        std::vector<std::string> out; size_t i = 0, n = s.size();
        while (i < n) {
            if (s[i] == '\'') {
                bool hit = false;
                for (const char* c : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
                    size_t L = strlen(c);
                    if (s.compare(i, L, c) == 0) { out.push_back(s.substr(i, L)); i += L; hit = true; break; }
                }
                if (hit) continue;
            }
            size_t j = i;
            if (cls((unsigned char)s[i]) == 3) {             // whitespace
                while (j < n && cls((unsigned char)s[j]) == 3) j++;
                if (j < n && j - i > 1 && s[j - 1] == ' ') j--;          // \s+(?!\S): leave one space for the word
                else if (j < n && j - i == 1 && s[i] == ' ') j = i;
                if (j > i) { out.push_back(s.substr(i, j - i)); i = j; continue; }
            }
            if (s[j] == ' ') j++;                            // optional leading space
            if (j >= n) { out.push_back(s.substr(i)); break; }
            const int c = cls((unsigned char)s[j]);
            if (c == 3) { out.push_back(s.substr(i, j - i)); i = j; continue; }
            while (j < n && cls((unsigned char)s[j]) == c) j++;
            out.push_back(s.substr(i, j - i)); i = j;
        }
        return out;
    }
    // Qwen2/3 pre-tokenizer, the regex alternatives tried in order at each position:
    //  (?i:'s|'t|'re|'ve|'m|'ll|'d) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
    static std::vector<std::string> pretok_qwen(const std::string& s) {
        std::vector<std::string> out; size_t i = 0; const size_t n = s.size();
        auto L = [&](size_t k) { return k < n && cls((unsigned char)s[k]) == 1; };
        auto N = [&](size_t k) { return k < n && cls((unsigned char)s[k]) == 2; };
        auto S = [&](size_t k) { return k < n && cls((unsigned char)s[k]) == 3; };
        auto NL = [&](size_t k) { return k < n && (s[k] == '\r' || s[k] == '\n'); };
        while (i < n) {
            if (s[i] == '\'') {
                bool hit = false;
                for (const char* c : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
                    const size_t len = strlen(c); bool eq = i + len <= n;
                    for (size_t k = 1; eq && k < len; k++) eq = tolower((unsigned char)s[i + k]) == c[k];
                    if (eq) { out.push_back(s.substr(i, len)); i += len; hit = true; break; }
                }
                if (hit) continue;
            }
            size_t j = i;
            if (L(i) || (!NL(i) && !N(i) && L(i + 1))) {                  // optional one non-letter, then letters
                j = L(i) ? i : i + 1;
                while (L(j)) j++;
                out.push_back(s.substr(i, j - i)); i = j; continue;
            }
            if (N(i)) { out.push_back(s.substr(i, 1)); i++; continue; }   // one digit
            j = i + (s[i] == ' ' ? 1 : 0);
            if (j < n && !S(j) && !L(j) && !N(j)) {                       // ' ?' + punctuation run + newlines
                while (j < n && !S(j) && !L(j) && !N(j)) j++;
                while (NL(j)) j++;
                out.push_back(s.substr(i, j - i)); i = j; continue;
            }
            j = i; while (S(j)) j++;                                       // whitespace run [i, j)
            size_t last_nl = std::string::npos;
            for (size_t k = i; k < j; k++) if (NL(k)) last_nl = k;
            if (last_nl != std::string::npos) { out.push_back(s.substr(i, last_nl + 1 - i)); i = last_nl + 1; continue; }
            if (j == n || j - i == 1) { out.push_back(s.substr(i, j - i)); i = j; continue; }
            out.push_back(s.substr(i, j - 1 - i)); i = j - 1;              // \s+(?!\S): leave one for the next word
        }
        return out;
    }
    bool qwen = false;
    std::vector<int> encode_word(const std::string& w) const {
        std::vector<int> parts;
        for (char c : w) { auto it = id.find(std::string(1, c)); parts.push_back(it == id.end() ? 3 : it->second); }
        while (parts.size() > 1) {                          // BPE: always apply the lowest-ranked merge
            int best = INT_MAX, bi = -1;
            for (size_t k = 0; k + 1 < parts.size(); k++) {
                auto it = rank.find(key(parts[k], parts[k + 1]));
                if (it != rank.end() && it->second < best) { best = it->second; bi = (int)k; }
            }
            if (bi < 0) break;
            parts[bi] = id.at(tok[parts[bi]] + tok[parts[bi + 1]]); parts.erase(parts.begin() + bi + 1);
        }
        return parts;
    }
    std::vector<int> encode(const std::string& s) const override {
        if (rank.empty()) die("model file has no BPE merges (run tools/add_merges.py)");
        std::vector<int> r;
        for (auto& w : qwen ? pretok_qwen(s) : pretok(s)) { auto e = encode_word(w); r.insert(r.end(), e.begin(), e.end()); }
        return r;
    }
};

// ------------------------------------------------------------------ SentencePiece-style BPE (Gemma)
// spaces -> U+2581, no pre-splitting, merges by rank (lowest first, leftmost on ties), unknown characters -> byte
// tokens <0xXX>. Pieces, token types and merges (left, right, merged ids in rank order) come from the .prna file.
struct SpmTokenizer : Tok {
    std::vector<std::string> tok; std::vector<uint8_t> type;
    std::unordered_map<std::string, int> id;
    std::unordered_map<uint64_t, std::pair<int, int>> merge;    // (left, right) -> (rank, merged)
    int byte_id[256];
    static uint64_t key(int a, int b) { return (uint64_t)(uint32_t)a << 32 | (uint32_t)b; }

    explicit SpmTokenizer(const Prna& M) {
        const Tensor& by = M.get("tokenizer.bytes", U8); const Tensor& of = M.get("tokenizer.offsets", U32);
        const uint32_t* o = (const uint32_t*)of.data;
        const uint8_t* ty = (const uint8_t*)M.get("tokenizer.types", U8).data;
        for (size_t i = 0; i + 1 < of.n; i++) {
            tok.emplace_back(by.data + o[i], o[i + 1] - o[i]); type.push_back(ty[i]);
            if (ty[i] == 1 && !id.count(tok.back())) id[tok.back()] = (int)i;      // normal pieces only
        }
        for (int b = 0; b < 256; b++) {
            char s[8]; snprintf(s, sizeof s, "<0x%02X>", b);
            auto it = std::find(tok.begin(), tok.end(), std::string(s));
            byte_id[b] = it == tok.end() ? (int)M.i("tokenizer.bos_id") : (int)(it - tok.begin());
        }
        const Tensor& mt = M.get("tokenizer.merges3", I32); const int32_t* mp = (const int32_t*)mt.data;
        for (size_t r = 0; r < mt.n / 3; r++) merge.emplace(key(mp[3 * r], mp[3 * r + 1]), std::make_pair((int)r, mp[3 * r + 2]));
        bos = (int)M.i("tokenizer.bos_id"); eos = (int)M.i("tokenizer.eos_id"); ok = true;
    }
    std::string decode(int t) const override {
        if (t < 0 || t >= (int)tok.size()) return std::string();
        const std::string& s = tok[t];
        if (type[t] == 6 && s.size() == 6) return std::string(1, (char)strtol(s.substr(3, 2).c_str(), nullptr, 16));
        if (type[t] == 3) return std::string();                 // control tokens (<bos>, <eos>, <pad> ...)
        std::string r;
        for (size_t i = 0; i < s.size(); i++) {
            if (i + 2 < s.size() && (unsigned char)s[i] == 0xE2 && (unsigned char)s[i + 1] == 0x96 && (unsigned char)s[i + 2] == 0x81) { r += ' '; i += 2; }
            else r += s[i];
        }
        return r;
    }
    std::vector<int> encode(const std::string& text) const override {
        std::vector<int> sym;
        for (size_t i = 0; i < text.size();) {
            const unsigned char c = (unsigned char)text[i];
            size_t n = c < 0x80 ? 1 : c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            if (i + n > text.size()) n = 1;
            const std::string ch = c == ' ' ? std::string("\xE2\x96\x81") : text.substr(i, n);
            auto it = id.find(ch);
            if (it != id.end()) sym.push_back(it->second);
            else for (size_t k = 0; k < n; k++) sym.push_back(byte_id[(unsigned char)text[i + k]]);
            i += n;
        }
        const int N = (int)sym.size();
        std::vector<int> nxt(N), prv(N);
        for (int i = 0; i < N; i++) { nxt[i] = i + 1 < N ? i + 1 : -1; prv[i] = i - 1; }
        struct Cand { int rank, pos, l, r; bool operator>(const Cand& o) const { return rank != o.rank ? rank > o.rank : pos > o.pos; } };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
        auto push = [&](int i) {
            if (i < 0 || nxt[i] < 0) return;
            auto it = merge.find(key(sym[i], sym[nxt[i]]));
            if (it != merge.end()) pq.push({it->second.first, i, sym[i], sym[nxt[i]]});
        };
        for (int i = 0; i < N; i++) push(i);
        while (!pq.empty()) {
            const Cand c = pq.top(); pq.pop();
            const int j = nxt[c.pos];
            if (sym[c.pos] != c.l || j < 0 || sym[j] != c.r) continue;          // stale
            sym[c.pos] = merge.at(key(c.l, c.r)).second;
            sym[j] = -1; nxt[c.pos] = nxt[j]; if (nxt[j] >= 0) prv[nxt[j]] = c.pos;
            push(prv[c.pos]); push(c.pos);
        }
        std::vector<int> out;
        for (int i = 0; i >= 0 && N > 0; i = nxt[i]) out.push_back(sym[i]);
        return out;
    }
};

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static bool CPU_MODE = false;
#define SYNC() do { if (!CPU_MODE) CK(clFinish(Q)); } while (0)

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: purana MODEL.prna [--device NAME] [--ppl ids.npy] [--prompt text] ... (see source)\n"); return 1; }
    std::map<std::string, std::string> opt;
    std::string dump_out;
    for (int i = 2; i < argc; i++) {
        std::string k = argv[i];
        if (k == "--bench" || k == "--chat" || k == "--raw" || k == "--cpu") opt[k] = "1";
        else if (k == "--dump-logits" && i + 2 < argc) { opt[k] = argv[++i]; dump_out = argv[++i]; }
        else if (i + 1 < argc) opt[k] = argv[++i];
        else die("bad argument " + k);
    }
    auto get = [&](const char* k, const char* d) { return opt.count(k) ? opt[k] : std::string(d); };
    SetConsoleOutputCP(CP_UTF8);

    double t0 = now();
    Prna M(argv[1]);
    const std::string arch = M.strs["general.arch"];
    if (arch != "opt" && arch != "gemma4" && arch != "qwen3") die("architecture '" + arch + "' not supported yet");
    const bool g4 = arch == "gemma4", qw = arch == "qwen3", chatmodel = g4 || qw;
    std::unique_ptr<Tok> tkp;
    if (g4) tkp.reset(new SpmTokenizer(M)); else tkp.reset(new Tokenizer(M));
    Tok& tk = *tkp;
    const int eot = chatmodel ? (int)M.i("tokenizer.eot_id") : -1;   // end of a chat turn
    auto sid = [&](const std::string& name) { return (int)M.i("tokenizer.id." + name); };
    auto user_turn = [&](const std::string& u) {
        std::vector<int> r;
        auto add = [&](const std::vector<int>& v) { r.insert(r.end(), v.begin(), v.end()); };
        if (g4) {                                // <|turn>user\nU<turn|>\n<|turn>model\n
            const int open = sid("<|turn>");
            r.push_back(open); add(tk.encode("user\n" + u)); r.push_back(eot); add(tk.encode("\n"));
            r.push_back(open); add(tk.encode("model\n"));
        } else {                                 // <|im_start|>user\nU<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
            const int open = sid("<|im_start|>");
            r.push_back(open); add(tk.encode("user\n" + u)); r.push_back(eot); add(tk.encode("\n"));
            r.push_back(open); add(tk.encode("assistant\n"));
            if (M.ints.count("tokenizer.id.<think>")) {   // thinking off, as enable_thinking=False
                r.push_back(sid("<think>")); add(tk.encode("\n\n")); r.push_back(sid("</think>")); add(tk.encode("\n\n"));
            }
        }
        return r;
    };

    if (opt.count("--tok-test")) {                          // CPU only
        auto ids = load_npy_ids(opt["--tok-test"].c_str());
        size_t st = (!ids.empty() && ids[0] == tk.bos) ? 1 : 0;
        std::string text; for (size_t i = st; i < ids.size(); i++) text += tk.decode(ids[i]);
        double t1 = now(); auto enc = tk.encode(text); double dt = now() - t1;
        size_t same = 0; while (same < enc.size() && same + st < ids.size() && enc[same] == ids[same + st]) same++;
        long diff = 0; std::string re; for (int t : enc) re += tk.decode(t);
        printf("tokenizer: %zu text bytes -> %zu ids (reference %zu) in %.2fs | identical prefix %zu ids | round-trip text %s\n",
               text.size(), enc.size(), ids.size() - st, dt, same, re == text ? "OK" : "DIFFERS");
        if (enc.size() == ids.size() - st) for (size_t i = 0; i < enc.size(); i++) diff += enc[i] != ids[i + st];
        printf("tokenizer: %s\n", (enc.size() == ids.size() - st && diff == 0) ? "EXACT MATCH with the HF tokenizer" :
               ("first mismatch at id " + std::to_string(same)).c_str());
        return 0;
    }

    const bool cpu = opt.count("--cpu") > 0;
    CPU_MODE = cpu;
    if (cpu && !g4) die("--cpu: only gemma4 models for now");
    if (cpu && !(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))) die("--cpu needs a CPU with AVX2 and FMA");
    std::string devname; cl_ulong devmem = 0;
    int nthreads = 1; cl_int e = 0;
    if (cpu) {
        SYSTEM_INFO si; GetSystemInfo(&si);
        const int logical = (int)si.dwNumberOfProcessors;
        nthreads = opt.count("--threads") ? std::max(1, atoi(opt["--threads"].c_str())) : std::max(1, logical / 2);
        devname = "CPU, " + std::to_string(nthreads) + " threads (AVX2)";
    } else {
        load_opencl();
        const std::string want = get("--device", "gfx804");
        cl_platform_id plats[8]; cl_uint np = 0; CK(clGetPlatformIDs(8, plats, &np));
        for (cl_uint i = 0; i < np && !DEV; i++) {
            cl_device_id devs[8]; cl_uint nd = 0;
            if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 8, devs, &nd) != 0) continue;
            for (cl_uint j = 0; j < nd; j++) {
                char name[256] = {0}; clGetDeviceInfo(devs[j], CL_DEVICE_NAME, sizeof(name), name, nullptr);
                if (strstr(name, want.c_str())) { DEV = devs[j]; devname = name; clGetDeviceInfo(DEV, CL_DEVICE_GLOBAL_MEM_SIZE, 8, &devmem, nullptr); break; }
            }
        }
        if (!DEV) die("GPU '" + want + "' not found");

        CTX = clCreateContext(nullptr, 1, &DEV, nullptr, nullptr, &e); CK(e);
        Q = clCreateCommandQueue(CTX, DEV, 0, &e); CK(e);
        clGetDeviceInfo(DEV, 0x1002 /* CL_DEVICE_MAX_COMPUTE_UNITS */, sizeof(NCU), &NCU, nullptr);
    }
    const std::string hs = get("--head", cpu ? "q4" : "q8"), kvs = get("--kv", "f16");
    const int qt = hs == "f16" ? 0 : hs == "q8" ? 1 : hs == "q4" ? 2 : -1;
    if (qt < 0) die("--head must be f16, q8 or q4");
    if (kvs != "f16" && kvs != "f32") die("--kv must be f16 or f32");
    MAXT = std::min<int>((int)M.i(arch + ".n_ctx"), 2048);
    if (opt.count("--ctx")) MAXT = std::min<int>((int)M.i(arch + ".n_ctx"), std::max(2, atoi(opt["--ctx"].c_str())));
    if (!cpu) {
        const std::string bopt = "-DMAXT=" + std::to_string(MAXT) + " -DNE=" + std::to_string(M.i(arch + ".n_embd")) +
                                 " -DKVH=" + (kvs == "f16" ? "1" : "0") +
                                 (qw ? " -DGQ=" + std::to_string(M.i("qwen3.n_head") / M.i("qwen3.n_kv_head")) +
                                       " -DGHD=" + std::to_string(M.i("qwen3.head_dim")) : std::string());
        const char* srcs[2] = {KSRC, KSRC_G4};
        cl_program prog = clCreateProgramWithSource(CTX, 2, srcs, nullptr, &e); CK(e);
        if (clBuildProgram(prog, 1, &DEV, bopt.c_str(), nullptr, nullptr) != 0) {
            static char log[65536]; clGetProgramBuildInfo(prog, DEV, CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr);
            fprintf(stderr, "%s\n", log); die("kernel build failed");
        }
        auto mk = [&](const char* n) { cl_kernel k = clCreateKernel(prog, n, &e); CK(e); return k; };
        K_rank = mk("lb_rank"); K_out = mk("lb_out"); K_head = mk("head"); K_embed = mk("embed_opt");
        K_nll = mk("nll"); K_apart = mk("attn_part"); K_acomb = mk("attn_combine"); K_ln = mk("layernorm");
        K_rms = mk("rmsnorm"); K_rmsadd = mk("rms_add"); K_hnr = mk("head_norm_rope"); K_kvs = mk("kv_store");
        K_ag4 = mk("attn_g4"); K_gm = mk("gelu_mul"); K_gmp = mk("gelu_mul_ple"); K_plemix = mk("ple_mix");
        K_embs = mk("embed_scaled"); K_cap = mk("softcap");
        K_ran = mk("rms_add_norm"); K_rms256 = mk("rmsnorm256"); K_qkvp = mk("qkv_post"); K_amq = mk("attn_mq");
        K_qkvg = mk("qkv_post_gqa"); K_agqa = mk("attn_gqa"); K_agt = mk("attn_gqa_t");
    }

    std::unique_ptr<Model> mp;
    if (cpu) mp.reset(new Gemma4CPU(M, qt, nthreads));
    else if (g4) mp.reset(new Gemma4(M, qt, kvs == "f16"));
    else if (qw) mp.reset(new Qwen3(M, qt, kvs == "f16"));
    else mp.reset(new OPT(M, qt, kvs == "f16"));
    Model& m = *mp;
    SYNC();
    {   // self-test: some drivers (e.g. AMD iGPU on Windows past its memory budget) skip kernels without
        // reporting an error. One token must give finite, non-constant logits.
        m.step(tk.ok ? tk.bos : 0, 0);
        const float* lg = m.read_logits();
        float lo = lg[0], hi = lg[0]; bool fin = true;
        for (int v = 0; v < m.V; v++) { fin &= std::isfinite(lg[v]) != 0; lo = std::min(lo, lg[v]); hi = std::max(hi, lg[v]); }
        if (!fin || hi == lo)
            die("self-test failed: the GPU returned " + std::string(fin ? "constant" : "non-finite") + " logits. "
                "The driver probably ran out of GPU memory without reporting it (" + std::to_string(GPU_BYTES >> 20) +
                " MB allocated). Try --ctx 512, --head q4, or another --device");
    }
    if (cpu) printf("device : %s\n", devname.c_str()); else printf("device : %s (%.1f GB)\n", devname.c_str(), devmem / 1073741824.0);
    printf("model  : %s | %s, ctx=%d | %.4f bits/weight\n", argv[1], m.describe().c_str(), MAXT,
           M.flts.count("littlebit.eff_bit_actual") ? M.flts["littlebit.eff_bit_actual"] : -1.0);
    printf("memory : LittleBit layers %.2f MB | embedding/head %s %.1f MB | KV cache %s %.1f MB | all GPU %.1f MB\n",
           m.lb_bytes / 1048576.0, hs.c_str(), m.head_bytes / 1048576.0, kvs.c_str(), m.kv_bytes / 1048576.0, GPU_BYTES / 1048576.0);
    printf("         loaded in %.2fs | %d GPU jobs per token\n", now() - t0, m.launches());

    if (opt.count("--dump-logits")) {
        auto ids = load_npy_ids(opt["--dump-logits"].c_str());
        const int n = std::min<int>((int)ids.size(), MAXT);
        FILE* f = fopen(dump_out.c_str(), "wb");
        for (int p = 0; p < n; p++) { m.step(ids[p], p); fwrite(m.read_logits(), 4, m.V, f); }
        fclose(f); printf("dumped logits of %d positions -> %s\n", n, dump_out.c_str());
        return 0;
    }

    if (opt.count("--profile") && cpu) die("--profile: GPU only");
    if (opt.count("--profile")) {                             // time each kind of GPU job at context T
        const int T = std::min(MAXT, atoi(opt["--profile"].c_str())), N = 30;
        for (int i = 0; i < T; i++) { m.step(100, i); if (i % 32 == 31) SYNC(); }
        SYNC();
        auto timeit = [&](const char* name, auto fn) {
            fn(); SYNC(); double s = now();
            for (int i = 0; i < N; i++) fn();
            SYNC(); printf("profile: %-38s %7.3f ms/token\n", name, (now() - s) / N * 1000);
        };
        timeit("full token", [&] { m.step(100, T - 1); });
        if (qw) {
            Qwen3& q = static_cast<Qwen3&>(m);
            timeit("output head", [&] { run_head_any(q.qt, q.E16, q.E8, q.E4, q.ES, q.a, q.logits, q.V, 0.0f); });
            timeit("LittleBit qkv (all layers)", [&] { for (auto& L : q.layers) L.qkv(q.a, q.qkvb, 0); });
            timeit("LittleBit gate+up (all layers)", [&] { for (auto& L : q.layers) L.gu(q.a, q.ffb, 5); });
            timeit("LittleBit down (all layers)", [&] { for (auto& L : q.layers) L.down(q.ffb, q.x, 1); });
            timeit("attention (all layers)", [&] { for (auto& L : q.layers) q.attention(L, T - 1); });
        } else if (!g4) {
            OPT& o = static_cast<OPT&>(m);
            timeit("attention (all layers)", [&] { for (auto& L : o.layers) o.attention(L, T - 1); });
            timeit("LittleBit qkv (all layers)", [&] { for (auto& L : o.layers) L.qkv(o.a, o.qkvb, 0); });
            timeit("LittleBit o (all layers)", [&] { for (auto& L : o.layers) L.o(o.att, o.qkvb, 0); });
            timeit("LittleBit fc1 (all layers)", [&] { for (auto& L : o.layers) L.fc1(o.a, o.ff, 2); });
            timeit("LittleBit fc2 (all layers)", [&] { for (auto& L : o.layers) L.fc2(o.ff, o.qkvb, 0); });
            timeit("layer norms (2 per layer + final)", [&] { for (int i = 0; i < 2 * o.NL + 1; i++) o.ln(o.lnfw, o.lnfb); });
            timeit("output head", [&] { o.run_head(); });
            timeit("embedding", [&] { run(K_embed, up(o.D, 64), 64, o.qt, o.E16, o.E8, o.E4, o.ES, o.pos, 100, 5, o.x); });
        } else {
            Gemma4& g = static_cast<Gemma4&>(m);
            timeit("attention (all layers)", [&] { for (auto& L : g.layers) g.attention(L, T - 1); });
            timeit("LittleBit q(kv) (all layers)", [&] { for (auto& L : g.layers) L.qkv(g.a, g.qkvb, 0); });
            timeit("LittleBit o (all layers)", [&] { for (auto& L : g.layers) L.o(g.att, g.tmp, 0); });
            timeit("LittleBit gate+up + GeGLU (all layers)", [&] { for (auto& L : g.layers) L.gu(g.a, g.ffb, 3); });
            timeit("LittleBit down (all layers)", [&] { for (auto& L : g.layers) L.down(g.ffb, g.tmp, 0); });
            timeit("LittleBit per-layer gate+up (all)", [&] { for (auto& L : g.layers) { L.pg(g.x, g.g2, 4, g.ple, 0); L.pu(g.g2, g.tmp, 0); } });
            timeit("LittleBit per-layer projection", [&] { g.pproj(g.x, g.plp, 0); });
            timeit("fused norm jobs (3 per layer)", [&] { for (int i = 0; i < 3 * g.NL; i++)
                run(K_ran, 256, 256, g.tmp, g.x, g.onorm, 1.0f, g.onorm, g.a, g.D, g.eps, 1); });
            timeit("q/k/v norm + RoPE + cache (all layers)", [&] { for (auto& L : g.layers) {
                Gemma4::Layer& S = g.layers[L.src];
                run(K_qkvp, (size_t)(g.NH + (L.shared ? 0 : 2)) * 64, 64, g.qkvb, L.qn, L.shared ? L.qn : L.kn, g.NH, L.hd,
                    g.invS, T - 1, g.eps, S.K, S.Vc); } });
            timeit("output head (soft-capped)", [&] { run_head_any(g.qt, g.E16, g.E8, g.E4, g.ES, g.a, g.logits, g.V, g.cap); });
            std::vector<float> row((size_t)g.NL * g.PD);
            const double s = now();
            for (int i = 0; i < N; i++) dequant_q5k(g.ple_tab + (size_t)(1000 + i * 7919) * g.ple_row, g.NL * g.PD, row.data(), 16.0f);
            printf("profile: %-38s %7.3f ms/token (CPU)\n", "per-layer table row (Q5_K dequant)", (now() - s) / N * 1000);
        }
        return 0;
    }

    if (opt.count("--ppl")) {
        auto ids = load_npy_ids(opt["--ppl"].c_str());
        const int sl = MAXT; int nw = (int)(ids.size() / sl);
        if (opt.count("--windows")) nw = std::min(nw, atoi(opt["--windows"].c_str()));
        printf("\nperplexity: %d windows x %d tokens (official LittleBit protocol)\n", nw, sl);
        double nll = 0; long n = 0; t0 = now();
        std::vector<float> w(sl);
        for (int s = 0; s < nw; s++) {
            const int* x = &ids[(size_t)s * sl];
            for (int p = 0; p < sl - 1; p++) {
                m.step(x[p], p);
                if (cpu) {                                    // -log softmax(logits)[target] on the host
                    const float* lg = m.read_logits(); float mx = lg[0];
                    for (int v = 1; v < m.V; v++) mx = std::max(mx, lg[v]);
                    double se = 0; for (int v = 0; v < m.V; v++) se += exp((double)(lg[v] - mx));
                    w[p] = (float)(log(se) + mx - lg[x[p + 1]]);
                    continue;
                }
                run(K_nll, 256, 256, m.logits, m.V, x[p + 1], m.nllb, p);
                if (p % 32 == 31) SYNC();          // keep the queue short (Windows GPU watchdog)
            }
            if (!cpu) CK(clEnqueueReadBuffer(Q, m.nllb, 1, 0, (size_t)(sl - 1) * 4, w.data(), 0, nullptr, nullptr));
            for (int p = 0; p < sl - 1; p++) nll += w[p];
            n += sl - 1;
            const double dt = now() - t0;
            printf("  window %3d/%d  running ppl %.4f  | %.0f tok/s | ETA %.0fs\n", s + 1, nw, exp(nll / n), n / dt,
                   dt / (s + 1) * (nw - s - 1));
            fflush(stdout);
        }
        printf("perplexity: %.4f over %ld tokens (%.1fs)\n", exp(nll / n), n, now() - t0);
    }

    if (opt.count("--bench")) {
        for (int i = 0; i < 16; i++) m.step(100 + i, i);
        SYNC();
        for (int T : {128, 1024, 2048}) {
            if (T > MAXT) continue;
            const int NB = 128; t0 = now();
            for (int i = 0; i < NB; i++) { m.step(100 + i, T - NB + i); if (i % 32 == 31) SYNC(); }
            SYNC();
            const double dt = (now() - t0) / NB;
            printf("bench : %s %.0f tok/s at context ~%d (%.2f ms/token)\n", cpu ? "CPU" : "GPU-only", 1.0 / dt, T, dt * 1000);
        }
    }

    // ---------------------------------------------------------------- sampling + streaming output
    const bool chat = opt.count("--chat") > 0;
    const int topk = atoi(get("--topk", "40").c_str());
    const float temp = (float)atof(get("--temp", chat ? "0.7" : "0.8").c_str());
    const float rep = (float)atof(get("--rep", chat ? "1.15" : "1.0").c_str());   // repetition penalty
    std::mt19937 rng((unsigned)atoi(get("--seed", "0").c_str()));
    std::vector<std::pair<float, int>> cand(m.V);
    std::vector<float> lgc(m.V);
    // pick the next token from the logits; tokens in `recent` are penalised (CTRL-style: divide/multiply by rep)
    auto sample = [&](const float* lg, const std::vector<int>& recent) {
        memcpy(lgc.data(), lg, (size_t)m.V * 4);
        if (rep != 1.0f) for (int t : recent) lgc[t] = lgc[t] > 0 ? lgc[t] / rep : lgc[t] * rep;
        if (temp <= 0) return (int)(std::max_element(lgc.begin(), lgc.end()) - lgc.begin());
        const int K = std::min(topk > 0 ? topk : m.V, m.V);
        auto gt = [](const std::pair<float, int>& a, const std::pair<float, int>& b) { return a.first > b.first; };
        if (K < m.V) {                                        // top-K in one pass with a K-entry min-heap
            cand.clear();
            for (int v = 0; v < m.V; v++) {
                if ((int)cand.size() < K) { cand.push_back({lgc[v], v}); std::push_heap(cand.begin(), cand.end(), gt); }
                else if (lgc[v] > cand.front().first) {
                    std::pop_heap(cand.begin(), cand.end(), gt); cand.back() = {lgc[v], v}; std::push_heap(cand.begin(), cand.end(), gt);
                }
            }
            std::sort_heap(cand.begin(), cand.end(), gt);    // descending
        } else {
            cand.resize(m.V);
            for (int v = 0; v < m.V; v++) cand[v] = {lgc[v], v};
            std::sort(cand.begin(), cand.end(), gt);
        }
        std::vector<double> pr(K); double s = 0;
        for (int k = 0; k < K; k++) { pr[k] = exp((cand[k].first - cand[0].first) / temp); s += pr[k]; }
        double r = std::uniform_real_distribution<double>(0, s)(rng); int k = 0;
        for (; k < K - 1; k++) { r -= pr[k]; if (r <= 0) break; }
        return cand[k].second;
    };
    std::string pending;                                      // print only complete UTF-8 characters
    auto emit = [&](const std::string& s, bool flush_all = false) {
        pending += s;
        size_t cut = pending.size(), k = pending.size();
        while (!flush_all && k > 0 && k + 4 > pending.size() && ((unsigned char)pending[k - 1] & 0xC0) == 0x80) k--;
        if (!flush_all && k > 0) {
            const unsigned char lead = (unsigned char)pending[k - 1];
            const size_t need = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
            if (pending.size() - (k - 1) < need) cut = k - 1;
        }
        printf("%s", pending.substr(0, cut).c_str()); fflush(stdout); pending.erase(0, cut);
    };
    auto tail = [](const std::vector<int>& v, size_t n) { return std::vector<int>(v.end() - std::min(n, v.size()), v.end()); };

    if (opt.count("--prompt") && !chat) {
        if (!tk.ok) die("model file has no tokenizer");
        const int ngen = atoi(get("--n", "64").c_str());
        std::vector<int> ids; if (!qw) ids.push_back(tk.bos);         // Qwen uses no BOS token
        const bool turn = chatmodel && !opt.count("--raw");
        if (turn) { auto t = user_turn(opt["--prompt"]); ids.insert(ids.end(), t.begin(), t.end()); }
        else { auto pe = tk.encode(opt["--prompt"]); ids.insert(ids.end(), pe.begin(), pe.end()); }
        if (ids.size() < 2 && qw) die("prompt too short");
        printf("\n--- prompt (%zu tokens%s), temperature %.2f, top-k %d, repetition penalty %.2f ---\n%s%s",
               ids.size(), turn ? ", chat turn" : "", temp, topk, rep, opt["--prompt"].c_str(), turn ? "\n" : "");
        fflush(stdout);
        t0 = now();
        for (size_t p = 0; p + 1 < ids.size(); p++) m.step(ids[p], (int)p);
        SYNC();
        const double tp = now() - t0;
        t0 = now(); int made = 0;
        for (; made < ngen && (int)ids.size() < MAXT; made++) {
            m.step(ids.back(), (int)ids.size() - 1);
            const int pick = sample(m.read_logits(), tail(ids, 64));
            if (pick == tk.eos || pick == eot) break;
            ids.push_back(pick); emit(tk.decode(pick));
        }
        emit("", true);
        const double tg = now() - t0;
        printf("\n---\nprompt: %zu tokens in %.2fs (%.0f tok/s) | generated %d tokens in %.2fs (%.1f tok/s, incl. sampling on CPU)\n",
               ids.size() - made, tp, (ids.size() - made - 1) / std::max(tp, 1e-9), made, tg, made / std::max(tg, 1e-9));
    }

    // ---------------------------------------------------------------- chat, gemma4: the model's own chat template
    // <|turn>user\n...<turn|>\n<|turn>model\n ... <turn|>\n ; the KV cache keeps the conversation.
    if (chat && chatmodel) {
        const int maxreply = atoi(get("--n", "256").c_str());
        std::vector<int> fed;
        auto feed = [&](const std::vector<int>& toks) { for (int t : toks) { m.step(t, (int)fed.size()); fed.push_back(t); } };
        auto reset = [&] { fed.clear(); if (!qw) feed({tk.bos}); };
        const bool tty = _isatty(_fileno(stdin));
        reset(); SYNC();
        printf("\nPurana chat - %s on %s.\nCommands: /reset (new conversation), /exit.  Temperature %.2f, top-k %d, "
               "repetition penalty %.2f\n\n", argv[1], devname.c_str(), temp, topk, rep);
        char line[4096]; size_t tout = 0; double tgen = 0;
        const std::vector<int> nl = tk.encode("\n");
        while (true) {
            printf("You: "); fflush(stdout);
            if (!fgets(line, sizeof line, stdin)) break;
            std::string u(line);
            while (!u.empty() && (u.back() == '\n' || u.back() == '\r')) u.pop_back();
            if (u.compare(0, 3, "\xEF\xBB\xBF") == 0) u.erase(0, 3);
            if (!tty) printf("%s\n", u.c_str());
            if (u.empty()) continue;
            if (u == "/exit" || u == "/quit") break;
            if (u == "/reset") { reset(); printf("(new conversation)\n\n"); continue; }
            std::vector<int> turn = user_turn(u);
            if ((int)(fed.size() + turn.size()) + maxreply + 4 > MAXT) { reset(); printf("(context full - starting a fresh conversation)\n"); }
            t0 = now(); feed(turn); SYNC(); const double tp = now() - t0;
            printf("Purana: "); fflush(stdout);
            t0 = now(); int n = 0;
            for (; n < maxreply; n++) {
                const int pick = sample(m.read_logits(), tail(fed, 64));
                if (pick == eot || pick == tk.eos) break;
                emit(tk.decode(pick)); feed({pick});
            }
            emit("", true);
            std::vector<int> close{eot}; close.insert(close.end(), nl.begin(), nl.end());
            feed(close); SYNC();
            const double tg = now() - t0; tout += n; tgen += tg;
            printf("\n   [%d tokens, %.1f tok/s | prompt %zu tokens in %.0f ms | context %zu/%d]\n\n",
                   n, n / std::max(tg, 1e-9), turn.size(), tp * 1000, fed.size(), MAXT);
        }
        printf("session: %zu tokens generated at %.1f tok/s average\n", tout, tout / std::max(tgen, 1e-9));
        return 0;
    }

    // ---------------------------------------------------------------- chat: a dialogue script the model continues
    // OPT is a base (completion) model, so the "chat" is a transcript with a few example turns; the model
    // writes the next Assistant line and we stop at the end of that line. The KV cache keeps the whole
    // conversation, so each turn only processes the new tokens.
    if (chat) {
        if (!tk.ok) die("model file has no tokenizer");
        const int maxreply = atoi(get("--n", "80").c_str());
        const std::string preamble =
            "A conversation between a User and a friendly, knowledgeable Assistant. The Assistant gives short, helpful answers.\n\n"
            "User: Hello, who are you?\n"
            "Assistant: Hi! I am Purana, a small language model running on your own computer.\n"
            "User: What is the capital of Japan?\n"
            "Assistant: The capital of Japan is Tokyo.\n"
            "User: Can you recommend a good book?\n"
            "Assistant: Sure. Many people enjoy \"To Kill a Mockingbird\" by Harper Lee.\n";
        std::vector<int> fed;                                 // tokens in the KV cache, in order
        auto feed = [&](const std::vector<int>& toks) { for (int t : toks) { m.step(t, (int)fed.size()); fed.push_back(t); } };
        auto reset = [&] { fed.clear(); std::vector<int> s{tk.bos}; auto p = tk.encode(preamble); s.insert(s.end(), p.begin(), p.end()); feed(s); };
        const bool tty = _isatty(_fileno(stdin));
        reset(); SYNC();
        printf("\nPurana chat - %s on %s. Base model: expect fluent but unreliable answers.\n"
               "Commands: /stats (speed so far), /reset (new conversation), /exit (shows the metrics).\n"
               "Temperature %.2f, top-k %d, repetition penalty %.2f\n\n",
               argv[1], devname.c_str(), temp, topk, rep);
        char line[4096];
        std::vector<int> nl = tk.encode("\n");
        // session metrics
        struct Turn { size_t in, out; double prefill, ttft, gen; };
        std::vector<Turn> turns;
        const double session_t0 = now();
        size_t peak_ctx = fed.size();
        auto stats = [&] {
            if (turns.empty()) { printf("(no turns yet)\n"); return; }
            size_t tin = 0, tout = 0; double tpre = 0, tgen = 0, tttft = 0, best = 0, worst = 1e30;
            for (auto& t : turns) {
                tin += t.in; tout += t.out; tpre += t.prefill; tgen += t.gen; tttft += t.ttft;
                if (t.out > 4) { const double r = t.out / t.gen; best = std::max(best, r); worst = std::min(worst, r); }
            }
            if (worst > 1e29) worst = 0;
            printf("\n==================== Purana session metrics ====================\n");
            printf(" device            : %s (%.1f GB)\n", devname.c_str(), devmem / 1073741824.0);
            printf(" model             : %s | %.4f bits/weight | head %s, KV %s\n", argv[1],
                   M.flts.count("littlebit.eff_bit_actual") ? M.flts["littlebit.eff_bit_actual"] : -1.0, hs.c_str(), kvs.c_str());
            printf(" GPU memory        : %.1f MB (LittleBit layers %.2f MB, head %.1f MB, KV cache %.1f MB)\n",
                   GPU_BYTES / 1048576.0, m.lb_bytes / 1048576.0, m.head_bytes / 1048576.0, m.kv_bytes / 1048576.0);
            printf(" turns             : %zu   (session %.0f s)\n", turns.size(), now() - session_t0);
            printf(" generated tokens  : %zu in %.2f s  ->  %.1f tok/s average (best %.1f, worst %.1f)\n",
                   tout, tgen, tout / std::max(tgen, 1e-9), best, worst);
            printf(" prompt tokens     : %zu in %.2f s  ->  %.1f tok/s (your messages, processed one by one)\n",
                   tin, tpre, tin / std::max(tpre, 1e-9));
            printf(" time to 1st token : %.0f ms average\n", tttft / turns.size() * 1000);
            printf(" ms per token      : %.2f ms (generation, incl. CPU sampling)\n", tgen / std::max<size_t>(tout, 1) * 1000);
            printf(" context           : %zu / %d tokens now, peak %zu\n", fed.size(), MAXT, peak_ctx);
            printf("================================================================\n");
        };
        while (true) {
            printf("You: "); fflush(stdout);
            if (!fgets(line, sizeof line, stdin)) break;
            std::string u(line);
            while (!u.empty() && (u.back() == '\n' || u.back() == '\r')) u.pop_back();
            if (u.compare(0, 3, "\xEF\xBB\xBF") == 0) u.erase(0, 3);   // UTF-8 byte-order mark from piped input
            if (!tty) printf("%s\n", u.c_str());
            if (u.empty()) continue;
            if (u == "/exit" || u == "/quit") break;
            if (u == "/reset") { reset(); printf("(new conversation)\n\n"); continue; }
            if (u == "/stats") { stats(); printf("\n"); continue; }
            std::vector<int> turn = tk.encode("User: " + u + "\nAssistant:");
            if ((int)(fed.size() + turn.size()) + maxreply + 8 > MAXT) { reset(); printf("(context full - starting a fresh conversation)\n"); }
            t0 = now();
            feed(turn); SYNC();
            const double tp = now() - t0;
            printf("Purana:"); fflush(stdout);
            t0 = now();
            std::vector<int> reply; std::string text;
            bool ended = false;
            double ttft = 0;
            for (int i = 0; i < maxreply; i++) {
                const int pick = sample(m.read_logits(), tail(fed, 64));
                if (i == 0) ttft = tp + (now() - t0);
                if (pick == tk.eos) break;
                std::string s = tk.decode(pick);
                const size_t cutp = s.find('\n');
                if (cutp != std::string::npos) { emit(s.substr(0, cutp)); ended = true; break; }   // end of the Assistant line
                text += s; emit(s); reply.push_back(pick);
                feed({pick});
                if (text.find("User:") != std::string::npos) { ended = true; break; }
            }
            (void)ended;
            emit("", true);
            feed(nl);                                         // close the line so the next turn starts cleanly
            SYNC();
            const double tg = now() - t0;
            peak_ctx = std::max(peak_ctx, fed.size());
            turns.push_back({turn.size(), reply.size(), tp, ttft, tg});
            printf("\n   [%zu tokens, %.0f tok/s | first token after %.0f ms | prompt %zu tokens in %.0f ms | context %zu/%d]\n\n",
                   reply.size(), reply.size() / std::max(tg, 1e-9), ttft * 1000, turn.size(), tp * 1000, fed.size(), MAXT);
        }
        stats();
    }
    return 0;
}
