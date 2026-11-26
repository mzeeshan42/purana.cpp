// lbrun.cpp - LittleBit Pythia-14M inference engine in C++ + OpenCL (no SDK needed).
//
// Loads a .lbit file written by export_lbit.py and runs the whole model on a GPU:
// embedding, layer norms, rotary, KV cache, attention, GELU, residuals, LittleBit 1-bit
// linear layers and the FP16 output head. OpenCL.dll (from the GPU driver) is loaded at
// runtime, so no OpenCL headers or import libraries are needed to build.
//
// build:  g++ -O2 -std=c++17 -static lbrun.cpp -o lbrun.exe
// usage:  lbrun.exe model.lbit [device=gfx804] [eval_tokens.bin|-] [n_generate=60]
#include <windows.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// ------------------------------------------------------------------ minimal OpenCL API
typedef int32_t cl_int; typedef uint32_t cl_uint; typedef uint64_t cl_ulong;
typedef struct _cl_platform_id* cl_platform_id; typedef struct _cl_device_id* cl_device_id;
typedef struct _cl_context* cl_context; typedef struct _cl_command_queue* cl_command_queue;
typedef struct _cl_program* cl_program; typedef struct _cl_kernel* cl_kernel;
typedef struct _cl_mem* cl_mem; typedef struct _cl_event* cl_event;
#define CLAPI __stdcall
static const cl_ulong CL_DEVICE_TYPE_GPU = 1 << 2;
static const cl_uint CL_DEVICE_NAME = 0x102B, CL_PROGRAM_BUILD_LOG = 0x1183;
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

static void die(const char* msg, int code = 0) { fprintf(stderr, "error: %s (%d)\n", msg, code); exit(1); }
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

// ------------------------------------------------------------------ kernels (same math as the Python engine)
static const char* KSRC = R"CLC(
#define MAXT 1024
__kernel void dense_h(__global const half* W, __global const float* x, int x_off,
                      __global float* y, int din, int accumulate) {
    const int row = get_group_id(0), lid = get_local_id(0);
    __local float red[64];
    __global const half* wr = W + (size_t)row * din;
    __global const float* xx = x + x_off;
    float acc = 0.0f;
    for (int j = lid; j < din / 8; j += 64) {
        const float8 w = vload_half8(j, wr), v = vload8(j, xx);
        acc += dot(w.lo, v.lo) + dot(w.hi, v.hi);
    }
    red[lid] = acc; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) { if (lid < s) red[lid] += red[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    if (lid == 0) y[row] = accumulate ? y[row] + red[0] : red[0];
}
__kernel void lb_rank(__global const uint* Vp, __global const float* x, int x_off,
                      __global const float* G, __global const float* L,
                      __global const int* rpath, __global const int* rlocal, __global const int* meta,
                      __global float* t, int nw_in, int din) {
    const int k = get_group_id(0), lid = get_local_id(0);
    __local float red[64];
    const int p = rpath[k];
    __global const float* g = G + (size_t)p * din;
    __global const float* xx = x + x_off;
    __global const uint* vr = Vp + (size_t)k * nw_in;
    float acc = 0.0f;
    for (int w = lid; w < nw_in; w += 64) {
        const uint word = vr[w];
        const int j0 = w * 32;
        for (int b = 0; b < 32; b++) { const float v = xx[j0 + b] * g[j0 + b]; acc += ((word >> b) & 1u) ? v : -v; }
    }
    red[lid] = acc; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) { if (lid < s) red[lid] += red[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    if (lid == 0) t[meta[p * 5] + rlocal[k]] = red[0] * L[k];
}
__kernel void lb_out(__global const uint* U, __global const float* t, __global const float* Hs,
                     __global const int* meta, __global const int* mstart, int nm,
                     __global float* y, int accumulate) {
    const int i = get_global_id(0);
    if (i >= mstart[nm]) return;
    int m = 0; while (i >= mstart[m + 1]) m++;
    const int li = i - mstart[m];
    float out = 0.0f;
    for (int pp = 0; pp < 2; pp++) {
        __global const int* me = meta + (2 * m + pp) * 5;
        const int toff = me[0], nw = me[1], uoff = me[2], hoff = me[3], dout = me[4];
        float acc = 0.0f;
        for (int w = 0; w < nw; w++) {
            const uint word = U[uoff + w * dout + li];
            for (int b = 0; b < 32; b++) { const float v = t[toff + w * 32 + b]; acc += ((word >> b) & 1u) ? v : -v; }
        }
        out += Hs[hoff + li] * acc;
    }
    y[i] = accumulate ? y[i] + out : out;
}
__kernel void embed(__global const float* E, int token, __global float* x, int D) {
    const int i = get_global_id(0); if (i < D) x[i] = E[(size_t)token * D + i];
}
__kernel void ln2(__global const float* x, __global const float* w1, __global const float* b1, __global float* y1,
                  __global const float* w2, __global const float* b2, __global float* y2, int D, float eps) {
    const int i = get_local_id(0); __local float red[256];
    const float v = x[i];
    red[i] = v; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = D / 2; s > 0; s >>= 1) { if (i < s) red[i] += red[i + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    const float mu = red[0] / D; barrier(CLK_LOCAL_MEM_FENCE);
    red[i] = (v - mu) * (v - mu); barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = D / 2; s > 0; s >>= 1) { if (i < s) red[i] += red[i + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    const float n = (v - mu) * rsqrt(red[0] / D + eps);
    y1[i] = n * w1[i] + b1[i]; y2[i] = n * w2[i] + b2[i];
}
__kernel void qkv_post(__global const float* qkv, __global const float* bias, __global float* qout,
                       __global float* Kc, __global float* Vc, int pos, int HD, int ROT,
                       __global const float* cosT, __global const float* sinT) {
    const int i = get_global_id(0), h = i / HD, d = i % HD, base = h * 3 * HD;
    float qv = qkv[base + d] + bias[base + d];
    float kv = qkv[base + HD + d] + bias[base + HD + d];
    const float vv = qkv[base + 2 * HD + d] + bias[base + 2 * HD + d];
    if (d < ROT) {
        const int hr = ROT / 2, pd = d < hr ? d + hr : d - hr;
        const float sg = d < hr ? -1.0f : 1.0f, c = cosT[pos * ROT + d], s = sinT[pos * ROT + d];
        const float qp = qkv[base + pd] + bias[base + pd], kp = qkv[base + HD + pd] + bias[base + HD + pd];
        qv = qv * c + sg * qp * s; kv = kv * c + sg * kp * s;
    }
    qout[i] = qv;
    const size_t ci = ((size_t)h * MAXT + pos) * HD + d;
    Kc[ci] = kv; Vc[ci] = vv;
}
__kernel void attn(__global const float* qv, __global const float* Kc, __global const float* Vc,
                   __global float* out, int T, int HD, float scale) {
    const int h = get_group_id(0), lid = get_local_id(0);
    __local float p[MAXT]; __local float red[64];
    __global const float* qh = qv + h * HD;
    float mx = -1e30f;
    for (int t = lid; t < T; t += 64) {
        __global const float* kr = Kc + ((size_t)h * MAXT + t) * HD;
        float s = 0.0f; for (int d = 0; d < HD; d++) s += qh[d] * kr[d];
        s *= scale; p[t] = s; mx = fmax(mx, s);
    }
    red[lid] = mx; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) { if (lid < s) red[lid] = fmax(red[lid], red[lid + s]); barrier(CLK_LOCAL_MEM_FENCE); }
    mx = red[0]; barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0.0f;
    for (int t = lid; t < T; t += 64) { const float e = exp(p[t] - mx); p[t] = e; sum += e; }
    red[lid] = sum; barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = 32; s > 0; s >>= 1) { if (lid < s) red[lid] += red[lid + s]; barrier(CLK_LOCAL_MEM_FENCE); }
    sum = red[0];
    for (int d = lid; d < HD; d += 64) {
        float acc = 0.0f;
        for (int t = 0; t < T; t++) acc += p[t] * Vc[((size_t)h * MAXT + t) * HD + d];
        out[h * HD + d] = acc / sum;
    }
}
__kernel void gelu_bias(__global float* u, __global const float* b, int n) {
    const int i = get_global_id(0);
    if (i < n) { const float v = u[i] + b[i]; u[i] = 0.5f * v * (1.0f + erf(v * 0.70710678f)); }
}
__kernel void residual(__global float* x, __global const float* a, __global const float* bo,
                       __global const float* m, __global const float* bd, int n) {
    const int i = get_global_id(0); if (i < n) x[i] += a[i] + bo[i] + m[i] + bd[i];
}
)CLC";
static const int MAXT = 1024;

// ------------------------------------------------------------------ GPU helpers
static cl_context CTX; static cl_command_queue Q; static cl_device_id DEV;

static cl_mem buf(size_t bytes, const void* host = nullptr) {
    cl_int e;
    cl_mem m = clCreateBuffer(CTX, host ? (CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR) : CL_MEM_READ_WRITE,
                              bytes, const_cast<void*>(host), &e);
    CK(e);
    if (!host) { std::vector<char> z(bytes, 0); CK(clEnqueueWriteBuffer(Q, m, 1, 0, bytes, z.data(), 0, nullptr, nullptr)); }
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
static size_t up64(size_t n) { return (n + 63) / 64 * 64; }

static cl_kernel K_dense, K_rank, K_out, K_embed, K_ln2, K_qkv, K_attn, K_gelu, K_resid;

// ------------------------------------------------------------------ model file
struct Reader {
    std::vector<char> d; size_t p = 0;
    explicit Reader(const char* fn) {
        FILE* f = fopen(fn, "rb"); if (!f) die("cannot open model/eval file");
        fseek(f, 0, SEEK_END); d.resize(ftell(f)); fseek(f, 0, SEEK_SET);
        if (fread(d.data(), 1, d.size(), f) != d.size()) die("short read");
        fclose(f);
    }
    template <class T> T get() { T v; memcpy(&v, &d[p], sizeof(T)); p += sizeof(T); return v; }
    template <class T> std::vector<T> vec(size_t n) { std::vector<T> v(n); memcpy(v.data(), &d[p], n * sizeof(T)); p += n * sizeof(T); return v; }
};

struct LBLinear {                    // one LittleBit linear layer = 2 paths, run as 2 GPU jobs
    int dout, din, R; size_t bits_bytes = 0;
    cl_mem Vp, U, G, L, Hs, rpath, rlocal, meta, mstart, t, bias;
    void load(Reader& r) {
        dout = r.get<int>(); din = r.get<int>();
        std::vector<uint32_t> Vall, Uall; std::vector<float> Gall, Lall, Hall;
        std::vector<int> rp, rl, me; int toff = 0, uoff = 0, hoff = 0; R = 0;
        for (int p = 0; p < 2; p++) {
            int rk = r.get<int>(), nw = r.get<int>();
            auto V = r.vec<uint32_t>((size_t)rk * din / 32), Uw = r.vec<uint32_t>((size_t)nw * dout);
            auto h = r.vec<float>(dout), g = r.vec<float>(din), l = r.vec<float>(rk);
            bits_bytes += (V.size() + Uw.size()) * 4 + 2 * (dout + din + rk);
            Vall.insert(Vall.end(), V.begin(), V.end()); Uall.insert(Uall.end(), Uw.begin(), Uw.end());
            Gall.insert(Gall.end(), g.begin(), g.end()); Lall.insert(Lall.end(), l.begin(), l.end());
            Hall.insert(Hall.end(), h.begin(), h.end());
            for (int k = 0; k < rk; k++) { rp.push_back(p); rl.push_back(k); }
            me.insert(me.end(), {toff, nw, uoff, hoff, dout});
            toff += nw * 32; uoff += nw * dout; hoff += dout; R += rk;
        }
        Vp = buf(Vall); U = buf(Uall); G = buf(Gall); L = buf(Lall); Hs = buf(Hall);
        rpath = buf(rp); rlocal = buf(rl); meta = buf(me);
        mstart = buf(std::vector<int>{0, dout}); t = buf((size_t)toff * 4);
        bias = buf(r.vec<float>(dout));
    }
    void operator()(cl_mem x, cl_mem y) {
        run(K_rank, (size_t)R * 64, 64, Vp, x, 0, G, L, rpath, rlocal, meta, t, din / 32, din);
        run(K_out, up64(dout), 64, U, t, Hs, meta, mstart, 1, y, 0);
    }
};

struct Layer { cl_mem ln1w, ln1b, ln2w, ln2b, K, V; LBLinear qkv, o, up, down; };

struct Model {
    int D, NH, NL, ROT, VOCAB, HD; float eps, base;
    std::vector<Layer> layers; cl_mem E, lnfw, lnfb, head, cosT, sinT;
    cl_mem x, a1, a2, qkv, qb, att, o, u, m, logits, dummy;
    std::vector<std::string> vocab; std::vector<int> prompt; size_t lb_bytes = 0;
    std::vector<float> host_logits;

    explicit Model(const char* fn) {
        Reader r(fn);
        if (memcmp(&r.d[0], "LBIT", 4)) die("not a .lbit file");
        r.p = 4; if (r.get<int>() != 1) die("bad version");
        D = r.get<int>(); NH = r.get<int>(); NL = r.get<int>(); ROT = r.get<int>(); VOCAB = r.get<int>();
        eps = r.get<float>(); base = r.get<float>(); HD = D / NH;
        if (D > 256 || (D & (D - 1))) die("engine needs D = power of two <= 256");
        E = buf(r.vec<float>((size_t)VOCAB * D));
        layers.resize(NL);
        for (auto& L : layers) {
            L.ln1w = buf(r.vec<float>(D)); L.ln1b = buf(r.vec<float>(D));
            L.ln2w = buf(r.vec<float>(D)); L.ln2b = buf(r.vec<float>(D));
            L.qkv.load(r); L.o.load(r); L.up.load(r); L.down.load(r);
            lb_bytes += L.qkv.bits_bytes + L.o.bits_bytes + L.up.bits_bytes + L.down.bits_bytes;
            L.K = buf((size_t)NH * MAXT * HD * 4); L.V = buf((size_t)NH * MAXT * HD * 4);
        }
        lnfw = buf(r.vec<float>(D)); lnfb = buf(r.vec<float>(D));
        head = buf(r.vec<uint16_t>((size_t)VOCAB * D));
        vocab.resize(VOCAB);
        for (auto& s : vocab) { int n = r.get<int>(); s.assign(&r.d[r.p], n); r.p += n; }
        int np = r.get<int>(); prompt = r.vec<int>(np);
        std::vector<float> c((size_t)MAXT * ROT), s((size_t)MAXT * ROT);
        for (int p = 0; p < MAXT; p++)
            for (int i = 0; i < ROT / 2; i++) {
                double ang = p / pow((double)base, 2.0 * i / ROT);
                c[p * ROT + i] = c[p * ROT + i + ROT / 2] = (float)cos(ang);
                s[p * ROT + i] = s[p * ROT + i + ROT / 2] = (float)sin(ang);
            }
        cosT = buf(c); sinT = buf(s);
        x = buf(D * 4); a1 = buf(D * 4); a2 = buf(D * 4); qkv = buf(3 * D * 4); qb = buf(D * 4);
        att = buf(D * 4); o = buf(D * 4); u = buf(4 * D * 4); m = buf(D * 4); dummy = buf(D * 4);
        logits = buf((size_t)VOCAB * 4); host_logits.resize(VOCAB);
    }

    // queue one token; read_logits=false lets us time pure GPU work
    const float* step(int token, int pos, bool read_logits = true) {
        if (pos >= MAXT) die("sequence longer than MAXT");
        const float scale = 1.0f / sqrtf((float)HD);
        run(K_embed, (size_t)D, 0, E, token, x, D);
        for (auto& L : layers) {
            run(K_ln2, (size_t)D, (size_t)D, x, L.ln1w, L.ln1b, a1, L.ln2w, L.ln2b, a2, D, eps);
            L.qkv(a1, qkv);
            run(K_qkv, (size_t)D, 0, qkv, L.qkv.bias, qb, L.K, L.V, pos, HD, ROT, cosT, sinT);
            run(K_attn, (size_t)NH * 64, 64, qb, L.K, L.V, att, pos + 1, HD, scale);
            L.o(att, o);
            L.up(a2, u);
            run(K_gelu, (size_t)4 * D, 0, u, L.up.bias, 4 * D);
            L.down(u, m);
            run(K_resid, (size_t)D, 0, x, o, L.o.bias, m, L.down.bias, D);
        }
        run(K_ln2, (size_t)D, (size_t)D, x, lnfw, lnfb, a1, lnfw, lnfb, dummy, D, eps);
        run(K_dense, (size_t)VOCAB * 64, 64, head, a1, 0, logits, D, 0);
        if (!read_logits) return nullptr;
        CK(clEnqueueReadBuffer(Q, logits, 1, 0, (size_t)VOCAB * 4, host_logits.data(), 0, nullptr, nullptr));
        return host_logits.data();
    }
};

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: lbrun model.lbit [device=gfx804] [eval_tokens.bin|-] [n_generate=60]\n"); return 1; }
    const char* want = argc > 2 ? argv[2] : "gfx804";
    const char* evalf = argc > 3 ? argv[3] : "-";
    const int ngen = argc > 4 ? atoi(argv[4]) : 60;
    SetConsoleOutputCP(CP_UTF8);
    load_opencl();

    // pick the GPU by name
    cl_platform_id plats[8]; cl_uint np = 0; CK(clGetPlatformIDs(8, plats, &np));
    std::string devname;
    for (cl_uint i = 0; i < np && !DEV; i++) {
        cl_device_id devs[8]; cl_uint nd = 0;
        if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 8, devs, &nd) != 0) continue;
        for (cl_uint j = 0; j < nd; j++) {
            char name[256] = {0}; clGetDeviceInfo(devs[j], CL_DEVICE_NAME, sizeof(name), name, nullptr);
            if (strstr(name, want)) { DEV = devs[j]; devname = name; break; }
        }
    }
    if (!DEV) die("GPU not found");
    cl_int e;
    CTX = clCreateContext(nullptr, 1, &DEV, nullptr, nullptr, &e); CK(e);
    Q = clCreateCommandQueue(CTX, DEV, 0, &e); CK(e);
    cl_program prog = clCreateProgramWithSource(CTX, 1, &KSRC, nullptr, &e); CK(e);
    if (clBuildProgram(prog, 1, &DEV, "", nullptr, nullptr) != 0) {
        char log[16384] = {0}; clGetProgramBuildInfo(prog, DEV, CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr);
        fprintf(stderr, "%s\n", log); die("kernel build failed");
    }
    auto mk = [&](const char* n) { cl_kernel k = clCreateKernel(prog, n, &e); CK(e); return k; };
    K_dense = mk("dense_h"); K_rank = mk("lb_rank"); K_out = mk("lb_out"); K_embed = mk("embed");
    K_ln2 = mk("ln2"); K_qkv = mk("qkv_post"); K_attn = mk("attn"); K_gelu = mk("gelu_bias"); K_resid = mk("residual");

    double t0 = now();
    Model M(argv[1]);
    CK(clFinish(Q));
    printf("device: %s | model %s: D=%d layers=%d vocab=%d | LittleBit layers %.0f KB | loaded in %.2fs\n",
           devname.c_str(), argv[1], M.D, M.NL, M.VOCAB, M.lb_bytes / 1024.0, now() - t0);

    if (strcmp(evalf, "-") != 0) {               // perplexity, token by token with the KV cache
        Reader r(evalf); int ns = r.get<int>(), sl = r.get<int>(); auto ids = r.vec<int>((size_t)ns * sl);
        double nll = 0; long n = 0; t0 = now();
        for (int s = 0; s < ns; s++)
            for (int p = 0; p < sl - 1; p++) {
                const float* lg = M.step(ids[(size_t)s * sl + p], p);
                double mx = -1e30; for (int v = 0; v < M.VOCAB; v++) mx = std::max(mx, (double)lg[v]);
                double se = 0; for (int v = 0; v < M.VOCAB; v++) se += exp(lg[v] - mx);
                nll += log(se) + mx - lg[ids[(size_t)s * sl + p + 1]]; n++;
            }
        double dt = now() - t0;
        printf("perplexity: %.2f over %ld tokens  (%.1fs, %.0f tok/s incl. reading 50k logits per token)\n",
               exp(nll / n), n, dt, n / dt);
    }

    // pure GPU speed: queue tokens without reading logits back
    for (int i = 0; i < 20; i++) M.step(100, i, false);
    CK(clFinish(Q)); t0 = now();
    const int NB = 400;
    for (int i = 0; i < NB; i++) { M.step(100 + i, i, false); }
    CK(clFinish(Q));
    printf("GPU-only speed: %.0f tok/s (%.2f ms per token, %d GPU jobs per token)\n",
           NB / (now() - t0), (now() - t0) / NB * 1000, 9 * M.NL + 3 + 4 * M.NL);

    // generation
    std::mt19937 rng(0); std::vector<int> ids = M.prompt;
    printf("\nprompt + generation (temperature 0.8):\n");
    for (int t : ids) printf("%s", M.vocab[t].c_str());
    for (size_t p = 0; p + 1 < ids.size(); p++) M.step(ids[p], (int)p);
    t0 = now();
    std::vector<double> pr(M.VOCAB);
    for (int g = 0; g < ngen; g++) {
        const float* lg = M.step(ids.back(), (int)ids.size() - 1);
        double mx = -1e30; for (int v = 0; v < M.VOCAB; v++) mx = std::max(mx, (double)lg[v] / 0.8);
        double s = 0; for (int v = 0; v < M.VOCAB; v++) { pr[v] = exp(lg[v] / 0.8 - mx); s += pr[v]; }
        double r = std::uniform_real_distribution<double>(0, s)(rng); int pick = 0;
        for (; pick < M.VOCAB - 1; pick++) { r -= pr[pick]; if (r <= 0) break; }
        ids.push_back(pick); printf("%s", M.vocab[pick].c_str()); fflush(stdout);
    }
    printf("\n\ngeneration: %.0f tok/s\n", ngen / (now() - t0));
    return 0;
}
