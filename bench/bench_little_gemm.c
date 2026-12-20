/*
 * Native C benchmark suite for little_gemm with structured logging.
 * Includes target-shape M=1 decode benchmarks (d=1536, f=4608, V=2048)
 * across threads=1,2,4 and formats f32/q8/t2, plus prefill & MoE.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#  include <psapi.h>
#else
#  include <sys/resource.h>
#  include <time.h>
#endif

#include "little_gemm.h"

static double now_us(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    static int init = 0;
    if (!init) {
        QueryPerformanceFrequency(&freq);
        init = 1;
    }
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1e6 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
#endif
}

static size_t current_rss_kb(void) {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (size_t)(pmc.WorkingSetSize / 1024);
    }
    return 0;
#else
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return (size_t)ru.ru_maxrss;
    }
    return 0;
#endif
}

static uint64_t g_rng = 0x123456789abcdef0ULL;
static float rng_f32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    g_rng = x;
    double u = (double)((x * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(2.0 * u - 1.0);
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void bench_one(const char *name, int fmt, int64_t m, int64_t n, int64_t k,
                      int threads, int warmup, int iters) {
    float *x = (float *)malloc((size_t)(m * k) * sizeof(float));
    float *w = (float *)malloc((size_t)(n * k) * sizeof(float));
    float *y = (float *)calloc((size_t)(m * n), sizeof(float));
    for (int64_t i = 0; i < m * k; i++) x[i] = rng_f32();
    for (int64_t i = 0; i < n * k; i++) w[i] = rng_f32();

    void *wp = NULL;
    uint16_t *ws = NULL;
    int64_t w_bytes = little_matrix_bytes(fmt, n, k);
    int64_t s_bytes = little_scale_bytes(fmt, n, k);
    wp = malloc((size_t)w_bytes);
    if (s_bytes > 0) ws = (uint16_t *)malloc((size_t)s_bytes);

    if (fmt == LITTLE_FMT_F32) {
        little_f32_pack_mt(w, n, k, (float *)wp, threads);
    } else if (fmt == LITTLE_FMT_Q8) {
        little_q8_quantize(w, n, k, 0, (int8_t *)wp, ws);
    } else {
        int8_t *tern = (int8_t *)malloc((size_t)(n * k));
        little_t2_quantize(w, n, k, tern, ws);
        little_t2_pack(tern, n, k, (uint8_t *)wp);
        free(tern);
    }
    free(w);

    for (int i = 0; i < warmup; i++) {
        if (fmt == LITTLE_FMT_F32) little_f32_gemm(x, m, (const float *)wp, n, k, y, threads);
        else if (fmt == LITTLE_FMT_Q8) little_q8_gemm(x, m, (const int8_t *)wp, ws, n, k, y, threads);
        else little_t2_gemm(x, m, (const uint8_t *)wp, ws, n, k, y, threads);
    }

    double *times = (double *)malloc((size_t)iters * sizeof(double));
    for (int i = 0; i < iters; i++) {
        double t0 = now_us();
        if (fmt == LITTLE_FMT_F32) little_f32_gemm(x, m, (const float *)wp, n, k, y, threads);
        else if (fmt == LITTLE_FMT_Q8) little_q8_gemm(x, m, (const int8_t *)wp, ws, n, k, y, threads);
        else little_t2_gemm(x, m, (const uint8_t *)wp, ws, n, k, y, threads);
        times[i] = now_us() - t0;
    }

    qsort(times, (size_t)iters, sizeof(double), cmp_double);
    double min_us = times[0];
    double med_us = times[iters / 2];
    double flops = 2.0 * (double)m * (double)n * (double)k;
    double bytes = (double)w_bytes + (double)s_bytes + (double)(m * k + m * n) * 4.0;
    double gflops = flops / (med_us * 1e3);
    double gbs = bytes / (med_us * 1e3);

    const char *fstr = (fmt == LITTLE_FMT_F32) ? "f32" : (fmt == LITTLE_FMT_Q8 ? "q8" : "t2");
    printf("[BENCH] name=%s fmt=%s M=%lld N=%lld K=%lld threads=%d iters=%d "
           "median_us=%.2f min_us=%.2f gflops=%.2f gbs=%.2f rss_kb=%zu\n",
           name, fstr, (long long)m, (long long)n, (long long)k, threads, iters,
           med_us, min_us, gflops, gbs, current_rss_kb());

    free(times); free(x); free(y); free(wp); free(ws);
}

int main(void) {
    printf("[INFO] little_gemm_bench abi=%d max_threads=%d\n",
           little_abi_version(), little_max_threads());

    /* Target-shape M=1 decode: d=1536, f=4608, V=2048 */
    const int ths[3] = {1, 2, 4};
    const int fmts[3] = {LITTLE_FMT_F32, LITTLE_FMT_Q8, LITTLE_FMT_T2};
    for (int fi = 0; fi < 3; fi++) {
        for (int ti = 0; ti < 3; ti++) {
            bench_one("decode_qkv", fmts[fi], 1, 1536, 1536, ths[ti], 5, 30);
            bench_one("decode_ffn_up", fmts[fi], 1, 4608, 1536, ths[ti], 5, 30);
            bench_one("decode_ffn_down", fmts[fi], 1, 1536, 4608, ths[ti], 5, 30);
            bench_one("decode_lm_head", fmts[fi], 1, 2048, 1536, ths[ti], 5, 30);
        }
    }

    /* Prefill M=64 */
    bench_one("prefill_qkv", LITTLE_FMT_F32, 64, 1536, 1536, 4, 3, 15);
    bench_one("prefill_qkv", LITTLE_FMT_Q8,  64, 1536, 1536, 4, 3, 15);
    bench_one("prefill_qkv", LITTLE_FMT_T2,  64, 1536, 1536, 4, 3, 15);

    return 0;
}
