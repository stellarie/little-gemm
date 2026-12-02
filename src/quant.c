#include "common.h"

INLINE void quant32(const float *x, __m256 inv, int8_t *q) {
    __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x), inv));
    __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 8), inv));
    __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 16), inv));
    __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 24), inv));
    i0 = _mm256_packs_epi32(i0, i1);
    i2 = _mm256_packs_epi32(i2, i3);
    i0 = _mm256_packs_epi16(i0, i2);
    /* The packs work per 128-bit lane. Restore the order. */
    i0 = _mm256_permutevar8x32_epi32(i0, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256((__m256i *)q, i0);
}

int64_t little_act_kp(int64_t k) { return round_up_i64(k, LITTLE_ACT_PAD); }

void little_quantize_row(const float *x, int64_t k, int64_t kp, int8_t *q,
                         float *xs, int32_t *bsum) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 vmax = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= k; i += 8)
        vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(x + i)));
    float amax = hmax256(vmax);
    for (; i < k; i++) {
        float a = fabsf(x[i]);
        if (a > amax) amax = a;
    }
    /* Same two float ops as the numpy reference. */
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    *xs = amax / 127.0f;
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 32 <= k; i += 32) quant32(x + i, vinv, q + i);
    if (i < k) {
        float tmp[32] = {0};
        memcpy(tmp, x + i, (size_t)(k - i) * sizeof(float));
        quant32(tmp, vinv, q + i);
        i += 32;
    }
    if (i < kp) memset(q + i, 0, (size_t)(kp - i));
    if (bsum) {
        const __m256i ones8 = _mm256_set1_epi8(1);
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (int64_t b = 0; b < kp / 128; b++) {
            __m256i s = _mm256_setzero_si256();
            for (int c = 0; c < 4; c++) {
                __m256i v = _mm256_loadu_si256((const __m256i *)(q + b * 128 + c * 32));
                s = _mm256_add_epi16(s, _mm256_maddubs_epi16(ones8, v));
            }
            bsum[b] = hsum256_epi32(_mm256_madd_epi16(s, ones16));
        }
    }
}

void little_act_quantize(const float *x, int64_t m, int64_t k, int8_t *xq,
                         float *xs, int32_t *bsum, int threads) {
    const int64_t kp = little_act_kp(k);
    const int64_t nbs = kp / 128;
    const int nt = clamp_threads(threads);
    if (nt == 1 || m < 32) {
        for (int64_t r = 0; r < m; r++)
            little_quantize_row(x + r * k, k, kp, xq + r * kp, xs + r,
                                bsum ? bsum + r * nbs : NULL);
        return;
    }
#pragma omp parallel for num_threads(nt) schedule(static)
    for (int64_t r = 0; r < m; r++)
        little_quantize_row(x + r * k, k, kp, xq + r * kp, xs + r,
                            bsum ? bsum + r * nbs : NULL);
}

/* Each 128 block gets its own scale, as in little_quantize_row. */
static void quantize_row_blk(const float *x, int64_t k, int64_t kp, int8_t *q,
                             float *xs) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int64_t b = 0; b < kp / 128; b++) {
        const int64_t k0 = b * 128;
        float tmp[128];
        const float *src = x + k0;
        if (k - k0 < 128) {
            memset(tmp, 0, sizeof tmp);
            memcpy(tmp, src, (size_t)(k - k0) * sizeof(float));
            src = tmp;
        }
        __m256 vmax = _mm256_setzero_ps();
        for (int i = 0; i < 128; i += 8)
            vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(src + i)));
        const float amax = hmax256(vmax);
        /* Same two float ops as the numpy reference. */
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        xs[b] = amax / 127.0f;
        const __m256 vinv = _mm256_set1_ps(inv);
        for (int i = 0; i < 128; i += 32) quant32(src + i, vinv, q + k0 + i);
    }
}

void little_act_quantize_blk(const float *x, int64_t m, int64_t k, int8_t *xq,
                             float *xs, int threads) {
    const int64_t kp = little_act_kp(k);
    const int64_t nbs = kp / 128;
    const int nt = clamp_threads(threads);
    if (nt == 1 || m < 32) {
        for (int64_t r = 0; r < m; r++)
            quantize_row_blk(x + r * k, k, kp, xq + r * kp, xs + r * nbs);
        return;
    }
#pragma omp parallel for num_threads(nt) schedule(static)
    for (int64_t r = 0; r < m; r++)
        quantize_row_blk(x + r * k, k, kp, xq + r * kp, xs + r * nbs);
}

int64_t little_q8_kp(int64_t k) { return round_up_i64(k, LITTLE_Q8_BLOCK); }

void little_q8_quantize(const float *w, int64_t n, int64_t k, int pow2_scale,
                        int8_t *wq, uint16_t *ws) {
    const int64_t kp = little_q8_kp(k);
    const int64_t nb = kp / LITTLE_Q8_BLOCK;
    for (int64_t r = 0; r < n; r++) {
        for (int64_t b = 0; b < nb; b++) {
            const int64_t k0 = b * LITTLE_Q8_BLOCK;
            const int64_t k1 = min_i64(k, k0 + LITTLE_Q8_BLOCK);
            float amax = 0.0f;
            for (int64_t i = k0; i < k1; i++) {
                float a = fabsf(w[r * k + i]);
                if (a > amax) amax = a;
            }
            float d = amax / 127.0f;
            if (pow2_scale && d > 0.0f) {
                int e;
                float mant = frexpf(d, &e); /* d = mant * 2^e, mant in [0.5,1) */
                d = ldexpf(1.0f, mant == 0.5f ? e - 1 : e);
            }
            if (d > 65504.0f) d = 65504.0f;
            const uint16_t d16 = f32_to_fp16(d);
            d = fp16_to_f32(d16);
            ws[r * nb + b] = d16;
            for (int64_t i = k0; i < k0 + LITTLE_Q8_BLOCK; i++) {
                int8_t q = 0;
                if (i < k && d != 0.0f) {
                    float v = nearbyintf(w[r * k + i] / d);
                    if (v > 127.0f) v = 127.0f;
                    if (v < -127.0f) v = -127.0f;
                    q = (int8_t)v;
                }
                wq[r * kp + i] = q;
            }
        }
    }
}

int64_t little_t2_kp(int64_t k) { return round_up_i64(k, LITTLE_T2_BLOCK); }

void little_t2_quantize(const float *w, int64_t n, int64_t k, int8_t *tern,
                        uint16_t *ws) {
    const int64_t nb = little_t2_kp(k) / LITTLE_T2_BLOCK;
    for (int64_t r = 0; r < n; r++) {
        for (int64_t b = 0; b < nb; b++) {
            const int64_t k0 = b * LITTLE_T2_BLOCK;
            const int64_t k1 = min_i64(k, k0 + LITTLE_T2_BLOCK);
            double sum = 0.0;
            for (int64_t i = k0; i < k1; i++) sum += fabs((double)w[r * k + i]);
            float d = k1 > k0 ? (float)(sum / (double)(k1 - k0)) : 0.0f;
            if (d > 65504.0f) d = 65504.0f;
            const uint16_t d16 = f32_to_fp16(d);
            d = fp16_to_f32(d16);
            ws[r * nb + b] = d16;
            for (int64_t i = k0; i < k1; i++) {
                int8_t q = 0;
                if (d != 0.0f) {
                    float v = nearbyintf(w[r * k + i] / d);
                    if (v > 1.0f) v = 1.0f;
                    if (v < -1.0f) v = -1.0f;
                    q = (int8_t)v;
                }
                tern[r * k + i] = q;
            }
        }
    }
}

void little_t2_pack(const int8_t *tern, int64_t n, int64_t k, uint8_t *packed) {
    const int64_t kp = little_t2_kp(k);
    const int64_t nb = kp / LITTLE_T2_BLOCK;
    for (int64_t r = 0; r < n; r++) {
        for (int64_t b = 0; b < nb; b++) {
            for (int j = 0; j < 32; j++) {
                unsigned byte = 0;
                for (int s = 0; s < 4; s++) {
                    int64_t i = b * LITTLE_T2_BLOCK + j + 32 * s;
                    int v = i < k ? tern[r * k + i] : 0;
                    byte |= (unsigned)((v + 1) & 3) << (2 * s);
                }
                packed[(r * nb + b) * 32 + j] = (uint8_t)byte;
            }
        }
    }
}

void little_t2_unpack(const uint8_t *packed, int64_t n, int64_t k, int8_t *tern) {
    const int64_t kp = little_t2_kp(k);
    const int64_t nb = kp / LITTLE_T2_BLOCK;
    for (int64_t r = 0; r < n; r++) {
        for (int64_t b = 0; b < nb; b++) {
            for (int j = 0; j < 32; j++) {
                unsigned byte = packed[(r * nb + b) * 32 + j];
                for (int s = 0; s < 4; s++) {
                    int64_t i = b * LITTLE_T2_BLOCK + j + 32 * s;
                    if (i < k) tern[r * k + i] = (int8_t)((int)((byte >> (2 * s)) & 3) - 1);
                }
            }
        }
    }
}
