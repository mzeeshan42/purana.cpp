// pc_test.cpp - run the ESP32 engine (tinylb.h, integer LittleBit) on the PC to check it.
// build: g++ -O2 -std=c++17 -I tiny/esp32c6_purana tiny/pc_test.cpp -o tiny/pc_test.exe
//   pc_test ppl  VAL.bin [windows]     bits per byte over non-overlapping windows of TL_WIN bytes
//   pc_test dump IDS.bin OUT.bin       float32 logits for every position (first TL_WIN bytes)
//   pc_test gen  "prompt" [n] [seed]   generate text
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>
#include "tinylb.h"

static TinyLB M;
static std::vector<unsigned char> readf(const char* fn) {
    FILE* f = fopen(fn, "rb"); if (!f) { perror(fn); exit(1); }
    std::vector<unsigned char> d; int c; while ((c = fgetc(f)) != EOF) d.push_back((unsigned char)c);
    fclose(f); return d;
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    if (argc < 3 || !M.init()) { fprintf(stderr, "usage: pc_test ppl|dump|gen ...\n"); return 1; }
    std::string mode = argv[1];
    if (mode == "ppl") {
        auto d = readf(argv[2]);
        int nw = (int)(d.size() / TL_WIN);
        if (argc > 3) nw = std::min(nw, atoi(argv[3]));
        double nll = 0; long n = 0; const double t0 = now();
        for (int w = 0; w < nw; w++) {
            M.reset();
            for (int p = 0; p < TL_WIN - 1; p++) {
                M.step(d[(size_t)w * TL_WIN + p]);
                float mx = -1e30f; for (int v = 0; v < 256; v++) mx = std::max(mx, M.logits[v]);
                double s = 0; for (int v = 0; v < 256; v++) s += exp(M.logits[v] - mx);
                nll += log(s) + mx - M.logits[d[(size_t)w * TL_WIN + p + 1]]; n++;
            }
        }
        printf("C engine (integer): %.4f bits/byte over %d windows of %d (%.0f bytes/s)\n", nll / n / log(2.0), nw, TL_WIN,
               n / (now() - t0));
    } else if (mode == "dump") {
        auto d = readf(argv[2]); FILE* f = fopen(argv[3], "wb");
        M.reset();
        for (size_t p = 0; p < d.size() && p < TL_WIN; p++) { M.step(d[p]); fwrite(M.logits, 4, 256, f); }
        fclose(f);
    } else if (mode == "gen") {
        std::string pr = argv[2]; const int n = argc > 3 ? atoi(argv[3]) : 300;
        uint32_t s = argc > 4 ? (uint32_t)atoi(argv[4]) * 2654435761u + 1 : 1;
        auto rnd = [&] { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; };
        std::vector<int> hist(pr.begin(), pr.end());
        M.reset(); printf("%s", pr.c_str());
        for (size_t i = 0; i + 1 < hist.size(); i++) M.step(hist[i]);
        const double t0 = now(); int made = 0;
        for (; made < n; made++) {
            if (M.pos == TL_WIN) {                     // window full: keep the last half and re-read it
                M.reset();
                std::vector<int> keep(hist.end() - TL_KEEP, hist.end());
                for (size_t i = 0; i + 1 < keep.size(); i++) M.step(keep[i]);
            }
            M.step(hist.back());
            const int c = tl_sample(M.logits, 0.8f, 20, rnd);
            if (c == TL_SEP) break;
            hist.push_back(c); putchar(c);
        }
        printf("\n[%d bytes, %.0f bytes/s on this PC]\n", made, made / (now() - t0));
    }
    return 0;
}
