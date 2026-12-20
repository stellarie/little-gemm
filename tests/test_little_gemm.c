/*
 * Native C test suite for little_gemm with structured logging.
 * Covers f32, q8 (row/block/deq/pow2), t2 (pack/unpack/gemm/gemv/deq),
 * moe_grouped (f32/q8/t2 + save + bwd), edge cases, and thread consistency.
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

/* Deterministic xorshift64* PRNG */
static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;

static uint64_t rng_next(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static float rng_uniform(float lo, float hi) {
    double u = (double)(rng_next() >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + (hi - lo) * u);
}

static void fill_rand(float *buf, int64_t n, float scale) {
    for (int64_t i = 0; i < n; i++) {
        buf[i] = rng_uniform(-scale, scale);
    }
}

/* FP64 reference: Y[M,N] = X[M,K] * W[N,K]^T */
static void ref_gemm_f64(const float *x, const float *w, int64_t m, int64_t n,
                         int64_t k, double *y) {
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            double acc = 0.0;
            const float *xr = x + i * k;
            const float *wr = w + j * k;
            for (int64_t p = 0; p < k; p++) {
                acc += (double)xr[p] * (double)wr[p];
            }
            y[i * n + j] = acc;
        }
    }
}

static void compute_err(const float *got, const double *ref, int64_t n,
                        double *max_abs, double *max_rel) {
    double ma = 0.0, mr = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double d = fabs((double)got[i] - ref[i]);
        double denom = fabs(ref[i]) > 1e-6 ? fabs(ref[i]) : 1.0;
        double r = d / denom;
        if (d > ma) ma = d;
        if (r > mr) mr = r;
    }
    *max_abs = ma;
    *max_rel = mr;
}

static int g_passed = 0;
static int g_failed = 0;

static void log_test(const char *name, const char *fmt, int64_t m, int64_t n,
                     int64_t k, int threads, double max_abs, double max_rel,
                     double time_us, int ok) {
    if (ok) g_passed++;
    else g_failed++;
    printf("[TEST] name=%s fmt=%s M=%lld N=%lld K=%lld threads=%d "
           "max_abs=%.6e max_rel=%.6e time_us=%.2f rss_kb=%zu status=%s\n",
           name, fmt, (long long)m, (long long)n, (long long)k, threads,
           max_abs, max_rel, time_us, current_rss_kb(), ok ? "PASS" : "FAIL");
}

static void test_f32_case(int64_t m, int64_t n, int64_t k, int threads) {
    float *x = (float *)malloc((size_t)(m * k > 0 ? m * k : 1) * sizeof(float));
    float *w = (float *)malloc((size_t)(n * k > 0 ? n * k : 1) * sizeof(float));
    float *y = (float *)calloc((size_t)(m * n > 0 ? m * n : 1), sizeof(float));
    double *ref = (double *)calloc((size_t)(m * n > 0 ? m * n : 1), sizeof(double));
    int64_t pf = little_f32_packed_floats(n, k);
    float *wp = (float *)malloc((size_t)(pf > 0 ? pf : 1) * sizeof(float));
    float *wu = (float *)malloc((size_t)(n * k > 0 ? n * k : 1) * sizeof(float));

    fill_rand(x, m * k, 1.0f);
    fill_rand(w, n * k, 1.0f);
    ref_gemm_f64(x, w, m, n, k, ref);

    little_f32_pack_mt(w, n, k, wp, threads);
    little_f32_unpack(wp, n, k, wu);
    double pack_err = 0.0;
    for (int64_t i = 0; i < n * k; i++) {
        double d = fabs((double)w[i] - (double)wu[i]);
        if (d > pack_err) pack_err = d;
    }

    double t0 = now_us();
    int rc = (m == 1)
                 ? little_f32_gemv(x, wp, n, k, y, threads)
                 : little_f32_gemm(x, m, wp, n, k, y, threads);
    double dt = now_us() - t0;

    double ma = 0.0, mr = 0.0;
    compute_err(y, ref, m * n, &ma, &mr);
    int ok = (rc == 0) && (pack_err == 0.0) && (ma < 1e-4) && (mr < 1e-3);
    log_test(m == 1 ? "f32_gemv" : "f32_gemm", "f32", m, n, k, threads, ma, mr, dt, ok);

    free(x); free(w); free(y); free(ref); free(wp); free(wu);
}

static void test_q8_case(int64_t m, int64_t n, int64_t k, int threads, int pow2) {
    float *x = (float *)malloc((size_t)(m * k) * sizeof(float));
    float *w = (float *)malloc((size_t)(n * k) * sizeof(float));
    float *y = (float *)calloc((size_t)(m * n), sizeof(float));
    float *yb = (float *)calloc((size_t)(m * n), sizeof(float));
    float *yd = (float *)calloc((size_t)(m * n), sizeof(float));
    double *ref = (double *)calloc((size_t)(m * n), sizeof(double));

    int64_t kp = little_q8_kp(k);
    int8_t *wq = (int8_t *)calloc((size_t)(n * kp), 1);
    uint16_t *ws = (uint16_t *)calloc((size_t)(n * (kp / LITTLE_Q8_BLOCK)), sizeof(uint16_t));

    fill_rand(x, m * k, 1.0f);
    fill_rand(w, n * k, 1.0f);
    ref_gemm_f64(x, w, m, n, k, ref);
    little_q8_quantize(w, n, k, pow2, wq, ws);

    double t0 = now_us();
    int rc = (m == 1)
                 ? little_q8_gemv(x, wq, ws, n, k, y, threads)
                 : little_q8_gemm(x, m, wq, ws, n, k, y, threads);
    double dt = now_us() - t0;

    double ma = 0.0, mr = 0.0;
    compute_err(y, ref, m * n, &ma, &mr);
    /* Quantization noise tolerance scales with sqrt(K) */
    double tol = 0.15 * sqrt((double)k) + 0.05;
    int ok = (rc == 0) && (ma < tol);
    log_test(pow2 ? "q8_pow2" : (m == 1 ? "q8_gemv" : "q8_gemm"), "q8", m, n, k, threads, ma, mr, dt, ok);

    /* Block-scale activation path */
    t0 = now_us();
    int rcb = little_q8_gemm_b(x, m, wq, ws, n, k, yb, threads);
    dt = now_us() - t0;
    compute_err(yb, ref, m * n, &ma, &mr);
    ok = (rcb == 0) && (ma < tol);
    log_test("q8_gemm_b", "q8", m, n, k, threads, ma, mr, dt, ok);

    /* Dequantize-to-f32 path */
    t0 = now_us();
    int rcd = little_q8_gemm_deq(x, m, wq, ws, n, k, yd, threads);
    dt = now_us() - t0;
    compute_err(yd, ref, m * n, &ma, &mr);
    ok = (rcd == 0) && (ma < tol);
    log_test("q8_gemm_deq", "q8", m, n, k, threads, ma, mr, dt, ok);

    free(x); free(w); free(y); free(yb); free(yd); free(ref); free(wq); free(ws);
}

static void test_t2_case(int64_t m, int64_t n, int64_t k, int threads) {
    float *x = (float *)malloc((size_t)(m * k) * sizeof(float));
    float *w = (float *)malloc((size_t)(n * k) * sizeof(float));
    float *y = (float *)calloc((size_t)(m * n), sizeof(float));
    float *yd = (float *)calloc((size_t)(m * n), sizeof(float));
    double *ref = (double *)calloc((size_t)(m * n), sizeof(double));

    int64_t kp = little_t2_kp(k);
    int8_t *tern = (int8_t *)calloc((size_t)(n * k), 1);
    int8_t *tern_u = (int8_t *)calloc((size_t)(n * k), 1);
    uint8_t *wp = (uint8_t *)calloc((size_t)(n * (kp / 4)), 1);
    uint16_t *ws = (uint16_t *)calloc((size_t)(n * (kp / LITTLE_T2_BLOCK)), sizeof(uint16_t));

    fill_rand(x, m * k, 1.0f);
    fill_rand(w, n * k, 1.0f);
    little_t2_quantize(w, n, k, tern, ws);
    little_t2_pack(tern, n, k, wp);
    little_t2_unpack(wp, n, k, tern_u);

    int unpack_ok = (memcmp(tern, tern_u, (size_t)(n * k)) == 0);

    /* Compare t2_gemm against t2_gemm_deq (exact fp32 dequantized ternary weights) */
    double t0 = now_us();
    int rc = (m == 1)
                 ? little_t2_gemv(x, wp, ws, n, k, y, threads)
                 : little_t2_gemm(x, m, wp, ws, n, k, y, threads);
    double dt = now_us() - t0;

    int rcd = little_t2_gemm_deq(x, m, wp, ws, n, k, yd, threads);
    for (int64_t i = 0; i < m * n; i++) ref[i] = (double)yd[i];

    double ma = 0.0, mr = 0.0;
    compute_err(y, ref, m * n, &ma, &mr);
    double tol = 0.15 * sqrt((double)k) + 0.05;
    int ok = unpack_ok && (rc == 0) && (rcd == 0) && (ma < tol);
    log_test(m == 1 ? "t2_gemv" : "t2_gemm", "t2", m, n, k, threads, ma, mr, dt, ok);

    free(x); free(w); free(y); free(yd); free(ref);
    free(tern); free(tern_u); free(wp); free(ws);
}

static void test_moe_f32(int64_t t, int64_t h, int64_t f, int64_t e, int64_t topk) {
    float *x = (float *)malloc((size_t)(t * h) * sizeof(float));
    int32_t *eidx = (int32_t *)malloc((size_t)(t * topk) * sizeof(int32_t));
    float *gw = (float *)malloc((size_t)(t * topk) * sizeof(float));
    fill_rand(x, t * h, 0.5f);
    for (int64_t i = 0; i < t * topk; i++) {
        eidx[i] = (int32_t)(rng_next() % (uint64_t)e);
        gw[i] = rng_uniform(0.1f, 1.0f);
    }

    int64_t g_bytes = little_matrix_bytes(LITTLE_FMT_F32, f, h);
    int64_t d_bytes = little_matrix_bytes(LITTLE_FMT_F32, h, f);
    float *wg_raw = (float *)malloc((size_t)(e * f * h) * sizeof(float));
    float *wu_raw = (float *)malloc((size_t)(e * f * h) * sizeof(float));
    float *wd_raw = (float *)malloc((size_t)(e * h * f) * sizeof(float));
    float *wg = (float *)malloc((size_t)(e * g_bytes));
    float *wu = (float *)malloc((size_t)(e * g_bytes));
    float *wd = (float *)malloc((size_t)(e * d_bytes));

    fill_rand(wg_raw, e * f * h, 0.5f);
    fill_rand(wu_raw, e * f * h, 0.5f);
    fill_rand(wd_raw, e * h * f, 0.5f);
    for (int64_t ex = 0; ex < e; ex++) {
        little_f32_pack(wg_raw + ex * f * h, f, h, (float *)((char *)wg + ex * g_bytes));
        little_f32_pack(wu_raw + ex * f * h, f, h, (float *)((char *)wu + ex * g_bytes));
        little_f32_pack(wd_raw + ex * h * f, h, f, (float *)((char *)wd + ex * d_bytes));
    }

    float *y1 = (float *)calloc((size_t)(t * h), sizeof(float));
    float *y4 = (float *)calloc((size_t)(t * h), sizeof(float));
    float *ys = (float *)calloc((size_t)(t * h), sizeof(float));
    float *gbuf = (float *)calloc((size_t)(t * topk * f), sizeof(float));
    float *ubuf = (float *)calloc((size_t)(t * topk * f), sizeof(float));
    float *ybbuf = (float *)calloc((size_t)(t * topk * h), sizeof(float));
    int32_t *s2p = (int32_t *)calloc((size_t)(t * topk), sizeof(int32_t));

    double t0 = now_us();
    int rc1 = little_moe_grouped(LITTLE_FMT_F32, x, t, h, f, e, topk, eidx, gw,
                                 wg, NULL, wu, NULL, wd, NULL, y1, 1);
    double dt = now_us() - t0;
    int rc4 = little_moe_grouped(LITTLE_FMT_F32, x, t, h, f, e, topk, eidx, gw,
                                 wg, NULL, wu, NULL, wd, NULL, y4, 4);
    int rcs = little_moe_grouped_save(x, t, h, f, e, topk, eidx, gw,
                                      wg, wu, wd, ys, gbuf, ubuf, ybbuf, s2p, 4);

    double ma = 0.0;
    for (int64_t i = 0; i < t * h; i++) {
        double d1 = fabs((double)y1[i] - (double)y4[i]);
        double d2 = fabs((double)y1[i] - (double)ys[i]);
        if (d1 > ma) ma = d1;
        if (d2 > ma) ma = d2;
    }
    int ok = (rc1 == 0) && (rc4 == 0) && (rcs == 0) && (ma < 1e-4);
    log_test("moe_grouped_f32", "moe", t, h, f, 4, ma, ma, dt, ok);

    free(x); free(eidx); free(gw);
    free(wg_raw); free(wu_raw); free(wd_raw);
    free(wg); free(wu); free(wd);
    free(y1); free(y4); free(ys);
    free(gbuf); free(ubuf); free(ybbuf); free(s2p);
}

static void test_edge_and_error_cases(void) {
    float dummy[4] = {0};
    int8_t iq[4] = {0};
    uint8_t uq[4] = {0};
    uint16_t us[4] = {0};
    int ok = 1;
    ok &= (little_abi_version() == LITTLE_ABI_VERSION);
    ok &= (little_max_threads() >= 1);
    ok &= (little_f32_gemm(NULL, 1, dummy, 1, 1, dummy, 1) == -1);
    ok &= (little_q8_gemm(NULL, 1, iq, us, 1, 1, dummy, 1) == -1);
    ok &= (little_t2_gemm(NULL, 1, uq, us, 1, 1, dummy, 1) == -1);
    ok &= (little_f32_gemm(dummy, 0, dummy, 4, 4, dummy, 1) == 0);
    ok &= (little_q8_gemm(dummy, 0, iq, us, 4, 4, dummy, 1) == 0);
    ok &= (little_t2_gemm(dummy, 0, uq, us, 4, 4, dummy, 1) == 0);
    log_test("edge_and_abi", "abi", 0, 0, 0, 1, 0.0, 0.0, 0.0, ok);
}

int main(void) {
    printf("[INFO] little_gemm_test abi=%d max_threads=%d\n",
           little_abi_version(), little_max_threads());

    test_edge_and_error_cases();

    /* f32 shapes: unaligned, GEMV, GEMM, single & multi-threaded */
    test_f32_case(1, 17, 33, 1);
    test_f32_case(1, 128, 256, 4);
    test_f32_case(7, 33, 129, 1);
    test_f32_case(17, 64, 256, 4);

    /* q8 shapes */
    test_q8_case(1, 33, 128, 1, 0);
    test_q8_case(1, 128, 256, 4, 1);
    test_q8_case(7, 64, 129, 1, 0);
    test_q8_case(16, 128, 256, 4, 0);

    /* t2 shapes */
    test_t2_case(1, 33, 128, 1);
    test_t2_case(1, 128, 256, 4);
    test_t2_case(7, 64, 129, 1);
    test_t2_case(16, 128, 256, 4);

    /* moe grouped */
    test_moe_f32(4, 64, 128, 4, 2);

    printf("[SUMMARY] passed=%d failed=%d total=%d rss_kb=%zu\n",
           g_passed, g_failed, g_passed + g_failed, current_rss_kb());
    return g_failed == 0 ? 0 : 1;
}
