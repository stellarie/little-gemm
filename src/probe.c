#include "common.h"

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#else
#  include <time.h>
#endif

/* omp_get_wtime ticks at 15.6 ms on Windows, too coarse for a 5 ms probe. */
static double now_s(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    LARGE_INTEGER c;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
}

/*
 * Peak-rate probes for the roofline. Each probe times a tight loop on every
 * thread between two barriers and reports the aggregate rate.
 */

#define FMA_CHAINS 12

static float fma_loop(int64_t iters) {
    __m256 a[FMA_CHAINS];
    for (int i = 0; i < FMA_CHAINS; i++) a[i] = _mm256_set1_ps(1.0f + 0.01f * (float)i);
    /* b*a + c converges to c/(1-b) = 1, so the values stay finite. */
    const __m256 b = _mm256_set1_ps(0.9999999f);
    const __m256 c = _mm256_set1_ps(1e-7f);
    for (int64_t it = 0; it < iters; it++)
        for (int i = 0; i < FMA_CHAINS; i++) a[i] = _mm256_fmadd_ps(a[i], b, c);
    __m256 s = a[0];
    for (int i = 1; i < FMA_CHAINS; i++) s = _mm256_add_ps(s, a[i]);
    return hsum256(s);
}

#define DOT_CHAINS 4

/* The empty asm hides the loop invariance of the operands from the compiler. */
static int32_t i8dot_loop(int64_t iters) {
    __m256i a[DOT_CHAINS], acc[DOT_CHAINS];
    for (int i = 0; i < DOT_CHAINS; i++) {
        a[i] = _mm256_set1_epi8((char)(i + 1));
        acc[i] = _mm256_setzero_si256();
    }
    const __m256i b = _mm256_set1_epi8(-3);
    const __m256i ones = _mm256_set1_epi16(1);
    for (int64_t it = 0; it < iters; it++) {
        for (int i = 0; i < DOT_CHAINS; i++) {
            __asm__ volatile("" : "+x"(a[i]));
            __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(a[i], b), ones);
            acc[i] = _mm256_add_epi32(acc[i], p);
        }
    }
    __m256i s = acc[0];
    for (int i = 1; i < DOT_CHAINS; i++) s = _mm256_add_epi32(s, acc[i]);
    return hsum256_epi32(s);
}

static volatile float g_sink_f;
static volatile int32_t g_sink_i;

double little_probe_fma_gflops(int threads, int64_t iters) {
    const int nt = clamp_threads(threads);
    double t0 = 0.0, t1 = 0.0;
    int actual = 1;
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
#ifdef _OPENMP
#pragma omp single
        actual = omp_get_num_threads();
#endif
        g_sink_f = fma_loop(1000);
#pragma omp barrier
#pragma omp master
        t0 = now_s();
#pragma omp barrier
        g_sink_f = fma_loop(iters);
#pragma omp barrier
#pragma omp master
        t1 = now_s();
    }
    const double flops = (double)FMA_CHAINS * 8.0 * 2.0 * (double)iters * actual;
    return t1 > t0 ? flops / (t1 - t0) / 1e9 : 0.0;
}

double little_probe_i8dot_gops(int threads, int64_t iters) {
    const int nt = clamp_threads(threads);
    double t0 = 0.0, t1 = 0.0;
    int actual = 1;
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
#ifdef _OPENMP
#pragma omp single
        actual = omp_get_num_threads();
#endif
        g_sink_i = i8dot_loop(1000);
#pragma omp barrier
#pragma omp master
        t0 = now_s();
#pragma omp barrier
        g_sink_i = i8dot_loop(iters);
#pragma omp barrier
#pragma omp master
        t1 = now_s();
    }
    /* One maddubs covers 32 multiply-adds, which is 64 operations. */
    const double ops = (double)DOT_CHAINS * 64.0 * (double)iters * actual;
    return t1 > t0 ? ops / (t1 - t0) / 1e9 : 0.0;
}

/* noipa stops the compiler from proving the call is loop invariant. */
__attribute__((noipa)) static uint32_t read_slice(const char *p, size_t bytes) {
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    for (size_t i = 0; i + 256 <= bytes; i += 256) {
        a0 = _mm256_add_epi32(a0, _mm256_load_si256((const __m256i *)(p + i)));
        a1 = _mm256_add_epi32(a1, _mm256_load_si256((const __m256i *)(p + i + 32)));
        a2 = _mm256_add_epi32(a2, _mm256_load_si256((const __m256i *)(p + i + 64)));
        a3 = _mm256_add_epi32(a3, _mm256_load_si256((const __m256i *)(p + i + 96)));
        a0 = _mm256_add_epi32(a0, _mm256_load_si256((const __m256i *)(p + i + 128)));
        a1 = _mm256_add_epi32(a1, _mm256_load_si256((const __m256i *)(p + i + 160)));
        a2 = _mm256_add_epi32(a2, _mm256_load_si256((const __m256i *)(p + i + 192)));
        a3 = _mm256_add_epi32(a3, _mm256_load_si256((const __m256i *)(p + i + 224)));
    }
    a0 = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
    return (uint32_t)hsum256_epi32(a0);
}

double little_probe_read_gbs(int threads, int64_t total_bytes, int64_t passes) {
    const int nt = clamp_threads(threads);
    const size_t per = ((size_t)total_bytes / (size_t)nt) & ~(size_t)255;
    if (per == 0 || passes <= 0) return 0.0;
    char *buf = (char *)little_alloc(per * (size_t)nt);
    if (!buf) return 0.0;
    double t0 = 0.0, t1 = 0.0;
    int actual = 1;
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#pragma omp single
        actual = omp_get_num_threads();
#endif
        char *mine = buf + per * (size_t)tid;
        memset(mine, 1, per);
        uint32_t s = read_slice(mine, per);
#pragma omp barrier
#pragma omp master
        t0 = now_s();
#pragma omp barrier
        for (int64_t p = 0; p < passes; p++) {
            __asm__ volatile("" ::: "memory");
            s += read_slice(mine, per);
        }
#pragma omp barrier
#pragma omp master
        t1 = now_s();
        g_sink_i = (int32_t)s;
    }
    little_free(buf);
    const double bytes = (double)per * actual * (double)passes;
    return t1 > t0 ? bytes / (t1 - t0) / 1e9 : 0.0;
}

double little_probe_fork_join_s(int threads, int64_t reps) {
    const int nt = clamp_threads(threads);
    if (reps <= 0) return 0.0;
    double t0 = 0.0, t1 = 0.0;
    for (int64_t r = 0; r < 100; r++) {
#pragma omp parallel num_threads(nt) if (nt > 1)
        { __asm__ volatile("" ::: "memory"); }
    }
    t0 = now_s();
    for (int64_t r = 0; r < reps; r++) {
#pragma omp parallel num_threads(nt) if (nt > 1)
        { __asm__ volatile("" ::: "memory"); }
    }
    t1 = now_s();
    return (t1 - t0) / (double)reps;
}
