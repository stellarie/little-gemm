#include "common.h"

/*
 * Dequantize-then-GEMM path for large M. It turns the quantized weights into
 * fp32 panels (an O(N*K) pass), then runs the f32 kernel. For M well above 16
 * the extra pass is small next to the O(M*N*K) GEMM, and the f32 kernel runs
 * closer to peak than the int8 dot path on a CPU without VNNI.
 */

#define DEQ_CHUNK 256

INLINE void deq_q8_chunk(const int8_t *wq, const uint16_t *ws, int64_t k0,
                         int64_t len, float *out) {
    for (int64_t i = 0; i < len; i += 32) {
        const float d = fp16_to_f32(ws[(k0 + i) / 32]);
        const __m256 dv = _mm256_set1_ps(d);
        for (int c = 0; c < 32; c += 8) {
            __m128i b8 = _mm_loadl_epi64((const __m128i *)(wq + k0 + i + c));
            __m256 v = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
            _mm256_storeu_ps(out + i + c, _mm256_mul_ps(v, dv));
        }
    }
}

INLINE void deq_t2_store32(__m256i v, __m256 dv, float *out) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    _mm256_storeu_ps(out,      _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), dv));
    _mm256_storeu_ps(out + 8,  _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), dv));
    _mm256_storeu_ps(out + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), dv));
    _mm256_storeu_ps(out + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), dv));
}

INLINE void deq_t2_chunk(const uint8_t *wp, const uint16_t *ws, int64_t k0,
                         int64_t len, float *out) {
    /* k0 is a multiple of 128, so the chunk covers whole blocks. */
    const __m256i mask = _mm256_set1_epi8(3);
    const __m256i one = _mm256_set1_epi8(1);
    for (int64_t i = 0; i < len; i += 128) {
        const int64_t b = (k0 + i) / 128;
        const __m256 dv = _mm256_set1_ps(fp16_to_f32(ws[b]));
        const __m256i raw = _mm256_loadu_si256((const __m256i *)(wp + b * 32));
        deq_t2_store32(_mm256_sub_epi8(_mm256_and_si256(raw, mask), one), dv, out + i);
        deq_t2_store32(_mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(raw, 2), mask), one), dv, out + i + 32);
        deq_t2_store32(_mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask), one), dv, out + i + 64);
        deq_t2_store32(_mm256_sub_epi8(_mm256_and_si256(_mm256_srli_epi16(raw, 6), mask), one), dv, out + i + 96);
    }
}

/* 8x8 transpose of row vectors, in place. */
INLINE void deq_tr8(__m256 r[8]) {
    __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]);
    __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
    __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]);
    __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
    __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
    r[0] = _mm256_permute2f128_ps(s0, s4, 0x20);
    r[1] = _mm256_permute2f128_ps(s1, s5, 0x20);
    r[2] = _mm256_permute2f128_ps(s2, s6, 0x20);
    r[3] = _mm256_permute2f128_ps(s3, s7, 0x20);
    r[4] = _mm256_permute2f128_ps(s0, s4, 0x31);
    r[5] = _mm256_permute2f128_ps(s1, s5, 0x31);
    r[6] = _mm256_permute2f128_ps(s2, s6, 0x31);
    r[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
}

typedef struct {
    int fmt;
    const void *wd;
    const uint16_t *ws;
    int64_t n, k, kp, nb;
    float *panels;
} deq_ctx;

/* Fills one 16-column panel, transposing 8 rows at a time. */
static void deq_panel(const deq_ctx *c, int64_t p) {
    float *dst = c->panels + p * 16 * c->k;
    float rows[8][DEQ_CHUNK];
    for (int g = 0; g < 2; g++) {
        const int64_t r0 = p * 16 + g * 8;
        for (int64_t k0 = 0; k0 < c->k; k0 += DEQ_CHUNK) {
            const int64_t len = min_i64(DEQ_CHUNK, c->k - k0);
            for (int j = 0; j < 8; j++) {
                const int64_t r = r0 + j;
                if (r >= c->n) {
                    memset(rows[j], 0, (size_t)len * sizeof(float));
                } else if (c->fmt == LITTLE_FMT_Q8) {
                    deq_q8_chunk((const int8_t *)c->wd + r * c->kp, c->ws + r * c->nb,
                                 k0, round_up_i64(len, 32), rows[j]);
                } else {
                    deq_t2_chunk((const uint8_t *)c->wd + r * c->nb * 32,
                                 c->ws + r * c->nb, k0, round_up_i64(len, 128), rows[j]);
                }
            }
            int64_t i = 0;
            for (; i + 8 <= len; i += 8) {
                __m256 v[8];
                for (int j = 0; j < 8; j++) v[j] = _mm256_loadu_ps(rows[j] + i);
                deq_tr8(v);
                for (int j = 0; j < 8; j++)
                    _mm256_storeu_ps(dst + (k0 + i + j) * 16 + g * 8, v[j]);
            }
            for (; i < len; i++)
                for (int j = 0; j < 8; j++)
                    dst[(k0 + i) * 16 + g * 8 + j] = rows[j][i];
        }
    }
}

static int deq_gemm(int fmt, const float *x, int64_t m, const void *wd,
                    const uint16_t *ws, int64_t n, int64_t k, float *y,
                    int threads) {
    if (!x || !wd || !ws || !y || m < 0 || n < 0 || k < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (k == 0) {
        memset(y, 0, (size_t)(m * n) * sizeof(float));
        return 0;
    }
    const int nt = clamp_threads(threads);
    const int64_t np = ceil_div_i64(n, 16);
    deq_ctx c;
    c.fmt = fmt;
    c.wd = wd;
    c.ws = ws;
    c.n = n;
    c.k = k;
    c.kp = fmt == LITTLE_FMT_Q8 ? little_q8_kp(k) : little_t2_kp(k);
    c.nb = fmt == LITTLE_FMT_Q8 ? c.kp / 32 : c.kp / 128;
    int owned;
    c.panels = (float *)little_scratch_get((size_t)(np * 16 * k) * sizeof(float), &owned);
    if (!c.panels) return -2;

    if (nt == 1 || np == 1) {
        for (int64_t p = 0; p < np; p++) deq_panel(&c, p);
    } else {
#pragma omp parallel for num_threads(nt) schedule(static)
        for (int64_t p = 0; p < np; p++) deq_panel(&c, p);
    }
    int rc = little_f32_gemm(x, m, c.panels, n, k, y, threads);
    little_scratch_put(c.panels, owned);
    return rc;
}

int little_q8_gemm_deq(const float *x, int64_t m, const int8_t *wq,
                       const uint16_t *ws, int64_t n, int64_t k, float *y,
                       int threads) {
    return deq_gemm(LITTLE_FMT_Q8, x, m, wq, ws, n, k, y, threads);
}

int little_t2_gemm_deq(const float *x, int64_t m, const uint8_t *wp,
                       const uint16_t *ws, int64_t n, int64_t k, float *y,
                       int threads) {
    return deq_gemm(LITTLE_FMT_T2, x, m, wp, ws, n, k, y, threads);
}
