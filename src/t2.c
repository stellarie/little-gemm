#include "common.h"

/*
 * t2 dot product. Weights are codes 0,1,2 for -1,0,+1. maddubs(code, x) has
 * unsigned codes of at most 2, so a pair sum is at most 2*2*127 = 508 and the
 * four partial sums of one block add to at most 2032. Neither saturates.
 * The offset is removed with the activation block sum:
 *   sum((code - 1) * x) = sum(code * x) - sum(x)
 */
#define T2_NR 4
#define T2_MR 4

INLINE void t2_load_scales(float sc[][8], int nr, const uint16_t *ws,
                           int64_t lds, int64_t b0, int cnt) {
    for (int r = 0; r < nr; r++) {
        if (cnt == 8) {
            __m128i h = _mm_loadu_si128((const __m128i *)(ws + r * lds + b0));
            _mm256_storeu_ps(sc[r], _mm256_cvtph_ps(h));
        } else {
            for (int j = 0; j < 8; j++)
                sc[r][j] = j < cnt ? fp16_to_f32(ws[r * lds + b0 + j]) : 0.0f;
        }
    }
}

/* Value j + 32*s of a block is in byte j, shift 2*s. */
#define T2_UNPACK(V, MASK, C0, C1, C2, C3)                                     \
    __m256i C0 = _mm256_and_si256(V, MASK);                                    \
    __m256i C1 = _mm256_and_si256(_mm256_srli_epi16(V, 2), MASK);              \
    __m256i C2 = _mm256_and_si256(_mm256_srli_epi16(V, 4), MASK);              \
    __m256i C3 = _mm256_and_si256(_mm256_srli_epi16(V, 6), MASK);

/* `corr` holds sum(x) of the block in lane 0. */
INLINE __m256i t2_dot128(__m256i c0, __m256i c1, __m256i c2, __m256i c3,
                         const int8_t *xp, __m256i ones, __m256i corr) {
    __m256i p = _mm256_maddubs_epi16(c0, _mm256_loadu_si256((const __m256i *)xp));
    p = _mm256_add_epi16(p, _mm256_maddubs_epi16(c1, _mm256_loadu_si256((const __m256i *)(xp + 32))));
    p = _mm256_add_epi16(p, _mm256_maddubs_epi16(c2, _mm256_loadu_si256((const __m256i *)(xp + 64))));
    p = _mm256_add_epi16(p, _mm256_maddubs_epi16(c3, _mm256_loadu_si256((const __m256i *)(xp + 96))));
    return _mm256_sub_epi32(_mm256_madd_epi16(p, ones), corr);
}

INLINE __m256i t2_corr(const int32_t *bs, int64_t idx) {
    return _mm256_zextsi128_si256(_mm_cvtsi32_si128(bs[idx]));
}

/*
 * Accumulators are named variables, not an array.
 * GCC keeps a 16-entry __m256 array in memory.
 * The order per output element is fixed, so every
 * tile shape gives identical bits.
 */

/* Decode tile: one activation row, nr weight rows. */
INLINE void t2_tile_row(int nr, const int8_t *xq, float xs, const int32_t *bs,
                        const uint8_t *wp, int64_t ldw, const uint16_t *ws,
                        int64_t lds, int64_t nb, float *y) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i mask3 = _mm256_set1_epi8(3);
    for (int64_t b0 = 0; b0 < nb; b0 += 8) {
        const int cnt = (int)min_i64(8, nb - b0);
        float sc[T2_NR][8];
        t2_load_scales(sc, nr, ws, lds, b0, cnt);
        for (int j = 0; j < cnt; j++) {
            const int64_t b = b0 + j;
            const __m256i corr = t2_corr(bs, b);
            const int8_t *xp = xq + b * 128;
#define T2_STEP(R, ACC)                                                        \
    if (nr > R) {                                                              \
        __m256i v = _mm256_loadu_si256((const __m256i *)(wp + R * ldw + b * 32)); \
        T2_UNPACK(v, mask3, c0, c1, c2, c3)                                    \
        __m256i q = t2_dot128(c0, c1, c2, c3, xp, ones, corr);                 \
        ACC = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_broadcast_ss(&sc[R][j]), ACC); \
    }
            T2_STEP(0, a0) T2_STEP(1, a1) T2_STEP(2, a2) T2_STEP(3, a3)
#undef T2_STEP
        }
    }
    y[0] = hsum256(a0) * xs;
    if (nr > 1) y[1] = hsum256(a1) * xs;
    if (nr > 2) y[2] = hsum256(a2) * xs;
    if (nr > 3) y[3] = hsum256(a3) * xs;
}

/* Batch tile: mr activation rows, one weight row.
 * The mr rows share one unpack of the weight block. */
INLINE void t2_tile_col(int mr, const int8_t *xq, int64_t ldx, const float *xs,
                        const int32_t *bs, int64_t ldbs, const uint8_t *wp,
                        const uint16_t *ws, int64_t nb, float *y, int64_t ldy) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    const __m256i ones = _mm256_set1_epi16(1);
    const __m256i mask3 = _mm256_set1_epi8(3);
    for (int64_t b0 = 0; b0 < nb; b0 += 8) {
        const int cnt = (int)min_i64(8, nb - b0);
        float sc[1][8];
        t2_load_scales(sc, 1, ws, nb, b0, cnt);
        for (int j = 0; j < cnt; j++) {
            const int64_t b = b0 + j;
            __m256i v = _mm256_loadu_si256((const __m256i *)(wp + b * 32));
            T2_UNPACK(v, mask3, c0, c1, c2, c3)
            const __m256 sv = _mm256_broadcast_ss(&sc[0][j]);
#define T2_ROW(I, ACC)                                                         \
    if (mr > I) {                                                              \
        __m256i q = t2_dot128(c0, c1, c2, c3, xq + I * ldx + b * 128, ones,    \
                              t2_corr(bs, I * ldbs + b));                      \
        ACC = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), sv, ACC);                 \
    }
            T2_ROW(0, a0) T2_ROW(1, a1) T2_ROW(2, a2) T2_ROW(3, a3)
#undef T2_ROW
        }
    }
    y[0] = hsum256(a0) * xs[0];
    if (mr > 1) y[ldy] = hsum256(a1) * xs[1];
    if (mr > 2) y[2 * ldy] = hsum256(a2) * xs[2];
    if (mr > 3) y[3 * ldy] = hsum256(a3) * xs[3];
}

static void t2_col_dispatch(int mr, const int8_t *xq, int64_t ldx, const float *xs,
                            const int32_t *bs, int64_t ldbs, const uint8_t *wp,
                            const uint16_t *ws, int64_t nb, float *y, int64_t ldy) {
    switch (mr) {
    case 1: t2_tile_col(1, xq, ldx, xs, bs, ldbs, wp, ws, nb, y, ldy); break;
    case 2: t2_tile_col(2, xq, ldx, xs, bs, ldbs, wp, ws, nb, y, ldy); break;
    case 3: t2_tile_col(3, xq, ldx, xs, bs, ldbs, wp, ws, nb, y, ldy); break;
    default: t2_tile_col(4, xq, ldx, xs, bs, ldbs, wp, ws, nb, y, ldy); break;
    }
}

static void t2_row_dispatch(int nr, const int8_t *xq, float xs, const int32_t *bs,
                            const uint8_t *wp, int64_t ldw, const uint16_t *ws,
                            int64_t lds, int64_t nb, float *y) {
    switch (nr) {
    case 1: t2_tile_row(1, xq, xs, bs, wp, ldw, ws, lds, nb, y); break;
    case 2: t2_tile_row(2, xq, xs, bs, wp, ldw, ws, lds, nb, y); break;
    case 3: t2_tile_row(3, xq, xs, bs, wp, ldw, ws, lds, nb, y); break;
    default: t2_tile_row(4, xq, xs, bs, wp, ldw, ws, lds, nb, y); break;
    }
}

void little_range_t2(const wmat *w, const act_view *a, int64_t m0, int64_t m1,
                     int64_t n0, int64_t n1, float *y, int64_t ldy) {
    const uint8_t *wp = (const uint8_t *)w->d;
    const int64_t nb = little_t2_kp(w->k) / LITTLE_T2_BLOCK;
    const int64_t ldw = nb * 32;
    const int64_t ldbs = a->ld / 128;
    if (m1 - m0 == 1) {
        for (int64_t n = n0; n < n1; n += T2_NR)
            t2_row_dispatch((int)min_i64(T2_NR, n1 - n), a->xq + m0 * a->ld,
                            a->xs[m0], a->bs + m0 * ldbs, wp + n * ldw, ldw,
                            w->s + n * nb, nb, nb, y + (n - n0));
        return;
    }
    for (int64_t n = n0; n < n1; n++) {
        for (int64_t m = m0; m < m1; m += T2_MR)
            t2_col_dispatch((int)min_i64(T2_MR, m1 - m), a->xq + m * a->ld, a->ld,
                            a->xs + m, a->bs + m * ldbs, ldbs, wp + n * ldw,
                            w->s + n * nb, nb, y + (m - m0) * ldy + (n - n0), ldy);
    }
}

#define T2_NG 16
#define T2_MBLK 64

int little_t2_gemm_q(const int8_t *xq, const float *xs, const int32_t *bsum,
                     int64_t m, const uint8_t *wp, const uint16_t *ws,
                     int64_t n, int64_t k, float *y, int threads) {
    if (!xq || !xs || !bsum || !wp || !ws || !y || m < 0 || n < 0 || k < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (k == 0) {
        memset(y, 0, (size_t)(m * n) * sizeof(float));
        return 0;
    }
    const int nt = clamp_threads(threads);
    const wmat w = {LITTLE_FMT_T2, wp, ws, n, k};
    const act_view a = {NULL, xq, xs, bsum, little_act_kp(k), NULL};
    if (nt == 1) {
        for (int64_t m0 = 0; m0 < m; m0 += (m == 1 ? 1 : T2_MBLK)) {
            int64_t m1 = m == 1 ? 1 : min_i64(m, m0 + T2_MBLK);
            little_range_t2(&w, &a, m0, m1, 0, n, y + m0 * n, n);
        }
        return 0;
    }
    if (m == 1) {
#pragma omp parallel num_threads(nt)
        {
            int tid = 0, nth = 1;
#ifdef _OPENMP
            tid = omp_get_thread_num();
            nth = omp_get_num_threads();
#endif
            int64_t per = round_up_i64(ceil_div_i64(n, nth), T2_NR);
            int64_t n0 = tid * per;
            int64_t n1 = min_i64(n, n0 + per);
            if (n0 < n) little_range_t2(&w, &a, 0, 1, n0, n1, y + n0, n);
        }
        return 0;
    }
    const int64_t ng = ceil_div_i64(n, T2_NG);
    const int64_t nmb = ceil_div_i64(m, T2_MBLK);
#pragma omp parallel for collapse(2) num_threads(nt) schedule(dynamic, 1)
    for (int64_t g = 0; g < ng; g++) {
        for (int64_t mb = 0; mb < nmb; mb++) {
            int64_t n0 = g * T2_NG, n1 = min_i64(n, n0 + T2_NG);
            int64_t m0 = mb * T2_MBLK, m1 = min_i64(m, m0 + T2_MBLK);
            little_range_t2(&w, &a, m0, m1, n0, n1, y + m0 * n + n0, n);
        }
    }
    return 0;
}

int little_t2_gemm(const float *x, int64_t m, const uint8_t *wp,
                   const uint16_t *ws, int64_t n, int64_t k, float *y,
                   int threads) {
    if (!x || !wp || !ws || !y || m < 0 || n < 0 || k < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (k == 0) {
        memset(y, 0, (size_t)(m * n) * sizeof(float));
        return 0;
    }
    const int64_t kpa = little_act_kp(k);
    const int64_t nbs = kpa / 128;
    size_t xq_bytes = (size_t)round_up_i64(m * kpa, 64);
    size_t xs_bytes = (size_t)round_up_i64(m * 4, 64);
    size_t bytes = xq_bytes + xs_bytes + (size_t)round_up_i64(m * nbs * 4, 64);
    int owned;
    char *buf = (char *)little_scratch_get(bytes, &owned);
    if (!buf) return -2;
    int8_t *xq = (int8_t *)buf;
    float *xs = (float *)(buf + xq_bytes);
    int32_t *bsum = (int32_t *)(buf + xq_bytes + xs_bytes);
    little_act_quantize(x, m, k, xq, xs, bsum, threads);
    int rc = little_t2_gemm_q(xq, xs, bsum, m, wp, ws, n, k, y, threads);
    little_scratch_put(buf, owned);
    return rc;
}

int little_t2_gemv(const float *x, const uint8_t *wp, const uint16_t *ws,
                   int64_t n, int64_t k, float *y, int threads) {
    return little_t2_gemm(x, 1, wp, ws, n, k, y, threads);
}
