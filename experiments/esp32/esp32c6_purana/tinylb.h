// tinylb.h - Purana tiny engine: integer LittleBit inference for byte-level models on microcontrollers.
//
// Written for the ESP32-C6 (RISC-V, 160 MHz, no FPU, 512 KB RAM) but plain C++: the same file is
// compiled on the PC to check it against the Python reference (tiny/pc_test.cpp).
//
// Integer where it matters (no FPU on the C6 -> every float op is emulated in software):
//   * LittleBit layers: activations scaled to int16, then sum of +-v per sign bit in int32 (no multiplies)
//   * KV cache int16 (one float scale per row), attention dot products in integer
//   * output head: int8 token table x int16 activations
// Float only for layer norms, softmax and the per-channel scales h, g, l.
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "model.h"

#ifndef TL_KV8
#define TL_KV8 1                      // 1: int8 KV cache (half the RAM), 0: int16
#endif
#ifndef TL_WIN
#define TL_WIN (TL_KV8 ? 128 : 64)    // context window on the device
#endif
#if TL_KV8
typedef int8_t kv_t;
#define TL_KVMAX 127.0f
#else
typedef int16_t kv_t;
#define TL_KVMAX 32767.0f
#endif
#ifndef TL_KEEP
#define TL_KEEP 32                    // when the window is full: restart it with the last TL_KEEP bytes
#endif
#if TL_WIN > TL_CTX
#error "TL_WIN must not exceed the trained context"
#endif
#define TL_HD (TL_D / TL_H)
// optional profiling: define TL_NOW() (microseconds) before including this file
#ifdef TL_NOW
#define TL_T0 uint32_t _t0 = TL_NOW()
#define TL_ADD(slot) prof[slot] += TL_NOW() - _t0; _t0 = TL_NOW()
#else
#define TL_T0
#define TL_ADD(slot)
#endif
enum { TL_P_LIN_IN, TL_P_LIN_BITS, TL_P_LIN_OUT, TL_P_ATTN, TL_P_NORM, TL_P_HEAD, TL_P_N };

struct TinyLB {
    float x[TL_D], a[TL_D], q[TL_D], k[TL_D], v[TL_D], att[TL_D], tmp[TL_FF], ff[TL_FF], y[TL_FF], logits[256];
    float t[TL_MAXR + 32], sc[TL_WIN];
    int16_t vq[TL_FF], xq[TL_FF], tq[TL_MAXR + 32], qq[TL_D], wq[TL_WIN];
    kv_t* Kq = nullptr; kv_t* Vq = nullptr;           // [L][WIN][D]
    float* Ks = nullptr; float* Vs = nullptr;         // [L][WIN]
    int pos = 0;
    uint32_t prof[TL_P_N] = {0};

    bool init() {
        Kq = (kv_t*)malloc(sizeof(kv_t) * TL_L * TL_WIN * TL_D);
        Vq = (kv_t*)malloc(sizeof(kv_t) * TL_L * TL_WIN * TL_D);
        Ks = (float*)malloc(sizeof(float) * TL_L * TL_WIN);
        Vs = (float*)malloc(sizeof(float) * TL_L * TL_WIN);
        pos = 0;
        return Kq && Vq && Ks && Vs;
    }
    static size_t kv_bytes() { return (sizeof(kv_t) * TL_D * 2 + sizeof(float) * 2) * TL_L * TL_WIN; }
    static float quantkv(const float* in, int n, kv_t* out) {
        float m = 0.0f;
        for (int i = 0; i < n; i++) { const float a = fabsf(in[i]); if (a > m) m = a; }
        if (m == 0.0f) { memset(out, 0, sizeof(kv_t) * n); return 0.0f; }
        const float inv = TL_KVMAX / m;
        for (int i = 0; i < n; i++) out[i] = (kv_t)lrintf(in[i] * inv);
        return m / TL_KVMAX;
    }

    // symmetric int16 quantization, returns the scale (value = q * scale)
    static float quant16(const float* in, int n, int16_t* out) {
        float m = 0.0f;
        for (int i = 0; i < n; i++) { const float a = fabsf(in[i]); if (a > m) m = a; }
        if (m == 0.0f) { memset(out, 0, sizeof(int16_t) * n); return 0.0f; }
        const float inv = 32767.0f / m;
        for (int i = 0; i < n; i++) out[i] = (int16_t)lrintf(in[i] * inv);
        return m / 32767.0f;
    }

    // Lookup tables for sign sums: for every group of 4 inputs, lut[16*c + m] = sum_i (bit i of m ? +v : -v).
    // Then each 4 weight bits cost ONE table read instead of 4 add/subtracts (built once per input vector,
    // reused by every rank row / output row).
    int32_t lut[(TL_FF > TL_MAXR + 32 ? TL_FF : TL_MAXR + 32) / 4 * 16];
    void build_lut(const int16_t* v, int n) {
        for (int c = 0; c < n / 4; c++) {
            const int32_t a = v[4 * c], b = v[4 * c + 1], d = v[4 * c + 2], e = v[4 * c + 3];
            int32_t* T = lut + 16 * c;
            T[0] = -a - b - d - e;
            T[1] = T[0] + 2 * a;
            T[2] = T[0] + 2 * b;  T[3] = T[1] + 2 * b;
            for (int m = 0; m < 4; m++) T[4 + m] = T[m] + 2 * d;
            for (int m = 0; m < 8; m++) T[8 + m] = T[m] + 2 * e;
        }
    }
    // sum of +v (bit 1) / -v (bit 0) over nw words, using the current lut
    inline int32_t signed_sum(const uint32_t* words, int nw) const {
        int32_t acc = 0;
        const int32_t* T = lut;
        for (int w = 0; w < nw; w++, T += 128) {
            const uint32_t bits = words[w];
            acc += T[bits & 15] + T[16 + ((bits >> 4) & 15)] + T[32 + ((bits >> 8) & 15)] + T[48 + ((bits >> 12) & 15)]
                 + T[64 + ((bits >> 16) & 15)] + T[80 + ((bits >> 20) & 15)] + T[96 + ((bits >> 24) & 15)] + T[112 + (bits >> 28)];
        }
        return acc;
    }

    // one LittleBit linear: out (mode) = bias + sum_paths h * (sign(U) (l * (sign(V) (g * in))))
    // The input arrives already quantized (xq * s_in, int16) - done once per vector, shared by q/k/v.
    // g * in is computed in integer (g stored as int16): int32 products, then a shift back to int16.
    // mode 0: out = y   1: out += y   2: out = relu(y)
    void lin(const TLLin& L, const int16_t* xq, float s_in, float* out, int mode) {
        TL_T0;
        for (int i = 0; i < L.dout; i++) y[i] = L.b[i];
        for (int p = 0; p < 2; p++) {
            const TLPath& P = L.p[p];
            const int nwi = L.din / 32, r = P.r, nwr = (r + 31) / 32;
            int32_t* pr = (int32_t*)tmp; int32_t mx = 0;
            for (int j = 0; j < L.din; j++) {
                const int32_t v = (int32_t)xq[j] * P.gq[j]; pr[j] = v;
                const int32_t av = v < 0 ? -v : v; if (av > mx) mx = av;
            }
            int sh = 0; while ((mx >> sh) > 32767) sh++;
            for (int j = 0; j < L.din; j++) vq[j] = (int16_t)(pr[j] >> sh);
            const float s1 = s_in * P.gs * (float)(1 << sh);
            TL_ADD(TL_P_LIN_IN);
            build_lut(vq, L.din);
            int32_t* ti = (int32_t*)tmp;                          // reuse tmp as integer scratch
            for (int kk = 0; kk < r; kk++) ti[kk] = signed_sum(P.V + kk * nwi, nwi);
            TL_ADD(TL_P_LIN_BITS);
            for (int kk = 0; kk < r; kk++) t[kk] = (float)ti[kk] * s1 * P.l[kk];
            const float s2 = quant16(t, r, tq);
            for (int kk = r; kk < nwr * 32; kk++) tq[kk] = 0;      // pad bits of U are +1 -> pad values 0
            TL_ADD(TL_P_LIN_OUT);
            build_lut(tq, nwr * 32);
            for (int i = 0; i < L.dout; i++) ti[i] = signed_sum(P.U + i * nwr, nwr);
            TL_ADD(TL_P_LIN_BITS);
            for (int i = 0; i < L.dout; i++) y[i] += P.h[i] * s2 * (float)ti[i];
            TL_ADD(TL_P_LIN_OUT);
        }
        if (mode == 1) for (int i = 0; i < L.dout; i++) out[i] += y[i];
        else if (mode == 2) for (int i = 0; i < L.dout; i++) out[i] = y[i] > 0.0f ? y[i] : 0.0f;
        else memcpy(out, y, sizeof(float) * L.dout);
    }

    static void layernorm(const float* x, const float* w, const float* b, float* o) {
        float mu = 0.0f, var = 0.0f;
        for (int i = 0; i < TL_D; i++) mu += x[i];
        mu /= TL_D;
        for (int i = 0; i < TL_D; i++) { const float d = x[i] - mu; var += d * d; }
        const float rs = 1.0f / sqrtf(var / TL_D + 1e-5f);
        for (int i = 0; i < TL_D; i++) o[i] = (x[i] - mu) * rs * w[i] + b[i];
    }

    // feed one byte at the current position; logits[] = scores for the next byte
    void step(int token) {
        for (int d = 0; d < TL_D; d++) x[d] = tl_tok_q[token * TL_D + d] * tl_tok_s[token] + tl_pos[pos * TL_D + d];
        const float scale = 1.0f / sqrtf((float)TL_HD);
        for (int l = 0; l < TL_L; l++) {
            const TLLayer& Ly = tl_layers[l];
            float s;
            { TL_T0; layernorm(x, Ly.ln1w, Ly.ln1b, a); s = quant16(a, TL_D, xq); TL_ADD(TL_P_NORM); }
            lin(Ly.q, xq, s, q, 0); lin(Ly.k, xq, s, k, 0); lin(Ly.v, xq, s, v, 0);
            TL_T0;
            kv_t* Kl = Kq + (size_t)l * TL_WIN * TL_D; kv_t* Vl = Vq + (size_t)l * TL_WIN * TL_D;
            Ks[l * TL_WIN + pos] = quantkv(k, TL_D, Kl + pos * TL_D);
            Vs[l * TL_WIN + pos] = quantkv(v, TL_D, Vl + pos * TL_D);
            const float sq = quant16(q, TL_D, qq);
            for (int h = 0; h < TL_H; h++) {
                const int o = h * TL_HD;
                float mx = -1e30f;
                for (int p = 0; p <= pos; p++) {
                    const kv_t* kr = Kl + p * TL_D + o;
                    int64_t dot = 0;
                    for (int d = 0; d < TL_HD; d++) dot += (int32_t)qq[o + d] * kr[d];
                    sc[p] = (float)dot * sq * Ks[l * TL_WIN + p] * scale;
                    if (sc[p] > mx) mx = sc[p];
                }
                float sum = 0.0f;
                for (int p = 0; p <= pos; p++) { sc[p] = expf(sc[p] - mx); sum += sc[p]; }
                for (int p = 0; p <= pos; p++) sc[p] = sc[p] / sum * Vs[l * TL_WIN + p];   // fold the V row scale in
                const float sw = quant16(sc, pos + 1, wq);
                for (int d = 0; d < TL_HD; d++) {
                    int64_t acc = 0;
                    for (int p = 0; p <= pos; p++) acc += (int32_t)wq[p] * Vl[p * TL_D + o + d];
                    att[o + d] = (float)acc * sw;
                }
            }
            TL_ADD(TL_P_ATTN);
            { TL_T0; s = quant16(att, TL_D, xq); TL_ADD(TL_P_LIN_IN); }
            lin(Ly.o, xq, s, x, 1);
            { TL_T0; layernorm(x, Ly.ln2w, Ly.ln2b, a); s = quant16(a, TL_D, xq); TL_ADD(TL_P_NORM); }
            lin(Ly.fc1, xq, s, ff, 2);
            { TL_T0; s = quant16(ff, TL_FF, xq); TL_ADD(TL_P_LIN_IN); }
            lin(Ly.fc2, xq, s, x, 1);
        }
        TL_T0;
        layernorm(x, tl_lnf_w, tl_lnf_b, a);
        TL_ADD(TL_P_NORM);
        const float sa = quant16(a, TL_D, qq);
        for (int vtok = 0; vtok < 256; vtok++) {
            const int8_t* e = tl_tok_q + vtok * TL_D;
            int32_t acc = 0;
            for (int d = 0; d < TL_D; d++) acc += (int32_t)qq[d] * e[d];
            logits[vtok] = (float)acc * sa * tl_tok_s[vtok];
        }
        TL_ADD(TL_P_HEAD);
        pos++;
    }
    void reset() { pos = 0; }
};

// sampling: temperature + top-k over the 256 bytes; rnd() returns a uniform 32-bit number
template <class R> static int tl_sample(const float* lg, float temp, int topk, R rnd) {
    int idx[256]; float p[256];
    for (int i = 0; i < 256; i++) idx[i] = i;
    for (int i = 0; i < topk; i++) {                 // partial selection sort (topk is small)
        int b = i;
        for (int j = i + 1; j < 256; j++) if (lg[idx[j]] > lg[idx[b]]) b = j;
        const int tmp = idx[i]; idx[i] = idx[b]; idx[b] = tmp;
    }
    float s = 0.0f;
    for (int i = 0; i < topk; i++) { p[i] = expf((lg[idx[i]] - lg[idx[0]]) / temp); s += p[i]; }
    float r = (float)(rnd() >> 8) / 16777216.0f * s;
    for (int i = 0; i < topk; i++) { r -= p[i]; if (r <= 0.0f) return idx[i]; }
    return idx[topk - 1];
}
