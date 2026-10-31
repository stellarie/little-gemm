#ifndef LITTLE_COMMON_H
#define LITTLE_COMMON_H

#include <immintrin.h>
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include "little_gemm.h"
#include "platform.h"

#define INLINE static inline __attribute__((always_inline))

INLINE int64_t round_up_i64(int64_t x, int64_t m) { return (x + m - 1) / m * m; }
INLINE int64_t ceil_div_i64(int64_t x, int64_t m) { return (x + m - 1) / m; }
INLINE int64_t min_i64(int64_t a, int64_t b) { return a < b ? a : b; }

INLINE int clamp_threads(int t) { return t < 1 ? 1 : t; }

/* Round to nearest even, like numpy astype. */
INLINE float fp16_to_f32(uint16_t h) { return _cvtsh_ss(h); }
INLINE uint16_t f32_to_fp16(float f) { return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT); }

INLINE float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

INLINE float hmax256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_max_ps(lo, hi);
    lo = _mm_max_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_max_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

INLINE int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    lo = _mm_add_epi32(lo, hi);
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(1, 0, 3, 2)));
    lo = _mm_add_epi32(lo, _mm_shuffle_epi32(lo, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(lo);
}

/* Cephes exp polynomial. Error is about 1e-7. */
INLINE __m256 exp256_ps(__m256 x) {
    x = _mm256_min_ps(x, _mm256_set1_ps(88.3762626647949f));
    x = _mm256_max_ps(x, _mm256_set1_ps(-88.3762626647949f));
    __m256 fx = _mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504088896341f),
                                _mm256_set1_ps(0.5f));
    fx = _mm256_floor_ps(fx);
    x = _mm256_sub_ps(x, _mm256_mul_ps(fx, _mm256_set1_ps(0.693359375f)));
    x = _mm256_sub_ps(x, _mm256_mul_ps(fx, _mm256_set1_ps(-2.12194440e-4f)));
    __m256 z = _mm256_mul_ps(x, x);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, z, _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
    __m256i n = _mm256_cvttps_epi32(fx);
    n = _mm256_slli_epi32(_mm256_add_epi32(n, _mm256_set1_epi32(0x7f)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(n));
}

void *little_alloc(size_t bytes);
void little_free(void *p);
void *little_scratch_get(size_t bytes, int *owned);
void little_scratch_put(void *p, int owned);

/* Activation rows, `ld` elements apart. */
typedef struct {
    const float *xf;   /* fp32 rows, used by the f32 format */
    const int8_t *xq;  /* int8 rows, used by q8 and t2 */
    const float *xs;   /* per-row scale for xq */
    const int32_t *bs; /* per-row, per-128-block sums of xq (t2 only) */
    int64_t ld;        /* elements between rows of xf or xq */
    const float *xsb;  /* per-128-block scales [rows][ld/128], q8 only; NULL = use xs */
} act_view;

/* `d` holds panels (f32), int8 (q8), or packed bytes (t2). */
typedef struct {
    int fmt;
    const void *d;
    const uint16_t *s;
    int64_t n, k;
} wmat;

/* Writes y[(m-m0)*ldy + (n-n0)] for the m and n ranges.
 * f32 needs n0 to be a multiple of 16.
 * Serial. Callers add OpenMP. */
void little_range_f32(const wmat *w, const act_view *a, int64_t m0, int64_t m1,
                      int64_t n0, int64_t n1, float *y, int64_t ldy);
void little_range_q8(const wmat *w, const act_view *a, int64_t m0, int64_t m1,
                     int64_t n0, int64_t n1, float *y, int64_t ldy);
void little_range_t2(const wmat *w, const act_view *a, int64_t m0, int64_t m1,
                     int64_t n0, int64_t n1, float *y, int64_t ldy);
void little_range(const wmat *w, const act_view *a, int64_t m0, int64_t m1,
                  int64_t n0, int64_t n1, float *y, int64_t ldy);

/* kp must be a multiple of 128. */
void little_quantize_row(const float *x, int64_t k, int64_t kp, int8_t *q,
                         float *xs, int32_t *bsum);

#endif
