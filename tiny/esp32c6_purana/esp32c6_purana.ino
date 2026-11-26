// esp32c6_purana.ino - Purana on a microcontroller: a tiny 1-bit (LittleBit) language model
// writing TinyStories-style text on an ESP32-C6 (RISC-V 160 MHz, no FPU, 512 KB RAM).
//
// Weights: model.h (const arrays -> stay in flash). Engine: tinylb.h (integer LittleBit kernels).
// Serial monitor at 115200: it writes a story, prints speed stats, then waits 8 s for a prompt
// (type one and press Enter), otherwise it starts the next story by itself.
#define TL_NOW() ((uint32_t)micros())
#include "tinylb.h"
#include "esp_random.h"

static TinyLB M;
static uint32_t rng_state = 1;
static uint32_t rnd() { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5; return rng_state; }

static const char* PROMPTS[] = {"Once upon a time", "One day, a little girl named Lily", "Tom had a big red ball.",
                                "The cat and the dog", "Once upon a time, there was a tiny robot"};
static int story = 0;

static size_t flash_bytes() {
    size_t b = sizeof(tl_tok_q) + sizeof(tl_tok_s) + sizeof(tl_pos);
    for (int l = 0; l < TL_L; l++) {
        const TLLin* ls[6] = {&tl_layers[l].q, &tl_layers[l].k, &tl_layers[l].v, &tl_layers[l].o, &tl_layers[l].fc1, &tl_layers[l].fc2};
        for (auto L : ls)
            for (int p = 0; p < 2; p++) {
                const int r = L->p[p].r;
                b += (size_t)r * (L->din / 32) * 4 + (size_t)L->dout * ((r + 31) / 32) * 4 + 4 * (L->din + L->dout + r);
            }
    }
    return b;
}

void setup() {
    Serial.begin(115200);
    const uint32_t t0 = millis();
    while (!Serial && millis() - t0 < 4000) delay(10);
    delay(500);
    rng_state = esp_random() | 1;
    const uint32_t heap0 = ESP.getFreeHeap();
    const bool ok = M.init();
    Serial.println();
    Serial.println("==================================================");
    Serial.println(" Purana on ESP32-C6 - 1-bit LittleBit language model");
    Serial.println("==================================================");
    Serial.printf(" chip      : %s rev %d, %d MHz, %d MB flash\n", ESP.getChipModel(), ESP.getChipRevision(),
                  ESP.getCpuFreqMHz(), (int)(ESP.getFlashChipSize() >> 20));
    Serial.printf(" model     : byte-level, %d layers, d=%d, %d heads, ff=%d, %.2f bits/weight\n", TL_L, TL_D, TL_H, TL_FF, TL_BPW);
    Serial.printf(" in flash  : %u KB of weights | context window %d bytes\n", (unsigned)(flash_bytes() >> 10), TL_WIN);
    Serial.printf(" RAM       : KV cache %u KB | free heap %u KB -> %u KB\n", (unsigned)(TinyLB::kv_bytes() >> 10),
                  (unsigned)(heap0 >> 10), (unsigned)(ESP.getFreeHeap() >> 10));
    if (!ok) { Serial.println(" ERROR: not enough RAM for the KV cache"); while (true) delay(1000); }
    Serial.println();
}

static void generate(const String& prompt, int n) {
    static int hist[1024]; int nh = 0;
    for (size_t i = 0; i < prompt.length() && nh < 512; i++) hist[nh++] = (uint8_t)prompt[i];
    Serial.print(prompt);
    M.reset();
    const uint32_t tp = micros();
    for (int i = nh > TL_WIN ? nh - TL_KEEP : 0; i < nh - 1; i++) M.step(hist[i]);
    const uint32_t prefill_us = micros() - tp, prefill_n = nh - 1;
    uint32_t t0 = micros(), made = 0, refills = 0, refill_us = 0;
    while ((int)made < n) {
        if (M.pos == TL_WIN) {                         // window full: keep the last half, re-read it
            const uint32_t tr = micros();
            M.reset();
            for (int i = nh - TL_KEEP; i < nh - 1; i++) M.step(hist[i]);
            refill_us += micros() - tr; refills++;
        }
        M.step(hist[nh - 1]);
        const int c = tl_sample(M.logits, 0.8f, 20, rnd);
        if (c == TL_SEP) break;
        if (nh == 1024) { memmove(hist, hist + 512, 512 * sizeof(int)); nh = 512; }
        hist[nh++] = c; made++;
        Serial.write((uint8_t)c);
    }
    const float gen_s = (micros() - t0 - refill_us) / 1e6f;
    Serial.println();
    Serial.println("--------------------------------------------------");
    Serial.printf(" generated : %u bytes in %.2f s -> %.2f tokens/s (%.0f ms/token)\n", (unsigned)made, gen_s,
                  made / gen_s, gen_s * 1000.0f / (made ? made : 1));
    Serial.printf(" prompt    : %u bytes in %.2f s | window refills: %u (%.2f s)\n", (unsigned)prefill_n,
                  prefill_us / 1e6f, (unsigned)refills, refill_us / 1e6f);
    uint32_t tot = 0; for (int i = 0; i < TL_P_N; i++) tot += M.prof[i];
    static const char* names[TL_P_N] = {"LittleBit: scale+quantize input", "LittleBit: 1-bit sums (LUT)",
                                        "LittleBit: output scales", "attention", "layer norms", "output head"};
    Serial.printf(" time split (all tokens incl. prompt/refills, %.1f s):\n", tot / 1e6f);
    for (int i = 0; i < TL_P_N; i++) Serial.printf("   %-34s %5.1f%%\n", names[i], 100.0f * M.prof[i] / (tot ? tot : 1));
    memset(M.prof, 0, sizeof(M.prof));
    Serial.printf(" free heap : %u KB\n", (unsigned)(ESP.getFreeHeap() >> 10));
    Serial.println("--------------------------------------------------");
}

void loop() {
    String p = PROMPTS[story++ % (sizeof(PROMPTS) / sizeof(PROMPTS[0]))];
    Serial.println("\nType a prompt + Enter within 8 s (or wait for an automatic story)...");
    const uint32_t t0 = millis();
    while (millis() - t0 < 8000) {
        if (Serial.available()) {
            String in = Serial.readStringUntil('\n'); in.trim();
            if (in.length()) { p = in; }
            break;
        }
        delay(20);
    }
    Serial.println();
    generate(p, 400);
}
