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

INLINE void deq_t2_chunk(const uint8_t *wp, const uint16_t *ws, int64_t k0,
                         int64_t len, float *out) {
    /* k0 is a multiple of 128, so the chunk covers whole blocks. */
    for (int64_t i = 0; i < len; i += 128) {
        const int64_t b = (k0 + i) / 128;
        const float d = fp16_to_f32(ws[b]);
        const uint8_t *src = wp + b * 32;
        for (int j = 0; j < 32; j++) {
            unsigned byte = src[j];
            for (int s = 0; s < 4; s++)
                out[i + j + 32 * s] = (float)((int)((byte >> (2 * s)) & 3) - 1) * d;
        }
    }
}

typedef struct {
    int fmt;
    const void *wd;
    const uint16_t *ws;
    int64_t n, k, kp, nb;
    float *panels;
} deq_ctx;

/* Fills one 16-column panel. Strided stores stay inside a 16 KB panel. */
static void deq_panel(const deq_ctx *c, int64_t p) {
    float *dst = c->panels + p * 16 * c->k;
    float row[DEQ_CHUNK];
    for (int j = 0; j < 16; j++) {
        const int64_t r = p * 16 + j;
        for (int64_t k0 = 0; k0 < c->k; k0 += DEQ_CHUNK) {
            const int64_t len = min_i64(DEQ_CHUNK, c->k - k0);
            if (r >= c->n) {
                for (int64_t i = 0; i < len; i++) dst[(k0 + i) * 16 + j] = 0.0f;
                continue;
            }
            if (c->fmt == LITTLE_FMT_Q8)
                deq_q8_chunk((const int8_t *)c->wd + r * c->kp, c->ws + r * c->nb,
                             k0, round_up_i64(len, 32), row);
            else
                deq_t2_chunk((const uint8_t *)c->wd + r * c->nb * 32,
                             c->ws + r * c->nb, k0, round_up_i64(len, 128), row);
            for (int64_t i = 0; i < len; i++) dst[(k0 + i) * 16 + j] = row[i];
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
