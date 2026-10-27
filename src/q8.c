#include "common.h"

/*
 * q8 dot product. vpmaddubsw wants unsigned x signed. The sign trick feeds it
 * |w| and sign(w)*x. Each int16 pair sum is at most 2*127*127 = 32258, below
 * 32767, so it cannot saturate while |w| <= 127 and |x| <= 127. The
 * quantizers never emit -128.
 */
INLINE __m256i q8_dot32(__m256i w, __m256i aw, __m256i x, __m256i ones) {
    __m256i sx = _mm256_sign_epi8(x, w);
    return _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), ones);
}

#define Q8_NR 4
#define Q8_MR 4

INLINE void q8_load_scales(float sc[][8], int nr, const uint16_t *ws,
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

/*
 * Accumulators are named variables, not an array.
 * GCC keeps a 16-entry __m256 array in memory and
 * stores it on every iteration.
 * The order per output element is fixed, so every
 * tile shape gives identical bits.
 */

/* Decode tile: one activation row, nr weight rows. */
INLINE void q8_tile_row(int nr, const int8_t *xq, float xs, const int8_t *wq,
                        int64_t ldw, const uint16_t *ws, int64_t lds,
                        int64_t nb, float *y) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    const __m256i ones = _mm256_set1_epi16(1);
    for (int64_t b0 = 0; b0 < nb; b0 += 8) {
        const int cnt = (int)min_i64(8, nb - b0);
        float sc[Q8_NR][8];
        q8_load_scales(sc, nr, ws, lds, b0, cnt);
        for (int j = 0; j < cnt; j++) {
            const int64_t b = b0 + j;
            const __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + b * 32));
#define Q8_STEP(R, ACC)                                                        \
    if (nr > R) {                                                              \
        __m256i w = _mm256_loadu_si256((const __m256i *)(wq + R * ldw + b * 32)); \
        __m256i q = q8_dot32(w, _mm256_sign_epi8(w, w), xv, ones);             \
        ACC = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_broadcast_ss(&sc[R][j]), ACC); \
    }
            Q8_STEP(0, a0) Q8_STEP(1, a1) Q8_STEP(2, a2) Q8_STEP(3, a3)
#undef Q8_STEP
        }
    }
    y[0] = hsum256(a0) * xs;
    if (nr > 1) y[1] = hsum256(a1) * xs;
    if (nr > 2) y[2] = hsum256(a2) * xs;
    if (nr > 3) y[3] = hsum256(a3) * xs;
}

/*
 * Block-scale tiles. One 8-block batch spans two 128 blocks of x.
 * The scale of each cell is ws * xsb, folded before the loop,
 * so the inner loop has the same shape as the row tiles.
 */
INLINE __m256 q8_xsb8(const float *xsb, int64_t b0, int cnt) {
    const int64_t a = b0 >> 2;
    const __m128 lo = _mm_set1_ps(xsb[a]);
    /* The second block is past the row when cnt <= 4. */
    const __m128 hi = cnt > 4 ? _mm_set1_ps(xsb[a + 1]) : _mm_setzero_ps();
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

/* Decode tile with block scales. xsb is the scale row of the activation. */
INLINE void q8_tile_row_blk(int nr, const int8_t *xq, const float *xsb,
                            const int8_t *wq, int64_t ldw, const uint16_t *ws,
                            int64_t lds, int64_t nb, float *y) {
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    const __m256i ones = _mm256_set1_epi16(1);
    for (int64_t b0 = 0; b0 < nb; b0 += 8) {
        const int cnt = (int)min_i64(8, nb - b0);
        float sc[Q8_NR][8];
        q8_load_scales(sc, nr, ws, lds, b0, cnt);
        const __m256 xsv = q8_xsb8(xsb, b0, cnt);
        for (int r = 0; r < nr; r++)
            _mm256_storeu_ps(sc[r], _mm256_mul_ps(_mm256_loadu_ps(sc[r]), xsv));
        for (int j = 0; j < cnt; j++) {
            const int64_t b = b0 + j;
            const __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + b * 32));
#define Q8_STEP(R, ACC)                                                        \
    if (nr > R) {                                                              \
        __m256i w = _mm256_loadu_si256((const __m256i *)(wq + R * ldw + b * 32)); \
        __m256i q = q8_dot32(w, _mm256_sign_epi8(w, w), xv, ones);             \
        ACC = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q), _mm256_broadcast_ss(&sc[R][j]), ACC); \
    }
            Q8_STEP(0, a0) Q8_STEP(1, a1) Q8_STEP(2, a2) Q8_STEP(3, a3)
#undef Q8_STEP
        }
    }
    y[0] = hsum256(a0);
    if (nr > 1) y[1] = hsum256(a1);
    if (nr > 2) y[2] = hsum256(a2);
    if (nr > 3) y[3] = hsum256(a3);
}

/* Batch tile with block scales. xsb rows are ldxs apart. */
INLINE void q8_tile_block_blk(int mr, int nr, const int8_t *xq, int64_t ldx,
                              const float *xsb, int64_t ldxs, const int8_t *wq,
                              int64_t ldw, const uint16_t *ws, int64_t lds,
                              int64_t nb, float *y, int64_t ldy) {
    __m256 a00 = _mm256_setzero_ps(), a01 = a00, a10 = a00, a11 = a00;
    __m256 a20 = a00, a21 = a00, a30 = a00, a31 = a00;
    const __m256i ones = _mm256_set1_epi16(1);
    for (int64_t b0 = 0; b0 < nb; b0 += 8) {
        const int cnt = (int)min_i64(8, nb - b0);
        float sc[Q8_NR][8];
        q8_load_scales(sc, nr, ws, lds, b0, cnt);
        float cs[Q8_MR][2][8];
        for (int i = 0; i < mr; i++) {
            const __m256 xsv = q8_xsb8(xsb + i * ldxs, b0, cnt);
            for (int r = 0; r < nr; r++)
                _mm256_storeu_ps(cs[i][r], _mm256_mul_ps(_mm256_loadu_ps(sc[r]), xsv));
        }
        for (int j = 0; j < cnt; j++) {
            const int64_t b = b0 + j;
            const __m256i w0 = _mm256_loadu_si256((const __m256i *)(wq + b * 32));
            const __m256i aw0 = _mm256_sign_epi8(w0, w0);
            __m256i w1 = w0, aw1 = aw0;
            if (nr > 1) {
                w1 = _mm256_loadu_si256((const __m256i *)(wq + ldw + b * 32));
                aw1 = _mm256_sign_epi8(w1, w1);
            }
#define Q8_CELL(I, ACC0, ACC1)                                                 \
    if (mr > I) {                                                              \
        const __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + I * ldx + b * 32)); \
        ACC0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q8_dot32(w0, aw0, xv, ones)), \
                               _mm256_broadcast_ss(&cs[I][0][j]), ACC0);       \
        if (nr > 1)                                                            \
            ACC1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q8_dot32(w1, aw1, xv, ones)), \
                                   _mm256_broadcast_ss(&cs[I][1][j]), ACC1);   \
    }
            Q8_CELL(0, a00, a01) Q8_CELL(1, a10, a11) Q8_CELL(2, a20, a21) Q8_CELL(3, a30, a31)
#undef Q8_CELL
        }
    }
#define Q8_STORE(I, ACC0, ACC1)                                                \
    if (mr > I) {                                                              \
        y[I * ldy] = hsum256(ACC0);                                            \
        if (nr > 1) y[I * ldy + 1] = hsum256(ACC1);                            \
    }
    Q8_STORE(0, a00, a01) Q8_STORE(1, a10, a11) Q8_STORE(2, a20, a21) Q8_STORE(3, a30, a31)
#undef Q8_STORE
}

/* Batch tile: mr activation rows, nr weight rows. */
INLINE void q8_tile_block(int mr, int nr, const int8_t *xq, int64_t ldx,
                          const float *xs, const int8_t *wq, int64_t ldw,
                          const uint16_t *ws, int64_t lds, int64_t nb,
                          float *y, int64_t ldy) {
    __m256 a00 = _mm256_setzero_ps(), a01 = a00, a10 = a00, a11 = a00;
    __m256 a20 = a00, a21 = a00, a30 = a00, a31 = a00;
    const __m256i ones = _mm256_set1_epi16(1);
    for (int64_t b0 = 0; b0 < nb; b0 += 8) {
        const int cnt = (int)min_i64(8, nb - b0);
        float sc[Q8_NR][8];
        q8_load_scales(sc, nr, ws, lds, b0, cnt);
        for (int j = 0; j < cnt; j++) {
            const int64_t b = b0 + j;
            const __m256i w0 = _mm256_loadu_si256((const __m256i *)(wq + b * 32));
            const __m256i aw0 = _mm256_sign_epi8(w0, w0);
            const __m256 s0 = _mm256_broadcast_ss(&sc[0][j]);
            __m256i w1 = w0, aw1 = aw0;
            __m256 s1 = s0;
            if (nr > 1) {
                w1 = _mm256_loadu_si256((const __m256i *)(wq + ldw + b * 32));
                aw1 = _mm256_sign_epi8(w1, w1);
                s1 = _mm256_broadcast_ss(&sc[1][j]);
            }
#define Q8_CELL(I, ACC0, ACC1)                                                 \
    if (mr > I) {                                                              \
        const __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + I * ldx + b * 32)); \
        ACC0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q8_dot32(w0, aw0, xv, ones)), s0, ACC0); \
        if (nr > 1)                                                            \
            ACC1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(q8_dot32(w1, aw1, xv, ones)), s1, ACC1); \
    }
            Q8_CELL(0, a00, a01) Q8_CELL(1, a10, a11) Q8_CELL(2, a20, a21) Q8_CELL(3, a30, a31)
#undef Q8_CELL
        }
    }
#define Q8_STORE(I, ACC0, ACC1)                                                \
    if (mr > I) {                                                              \
        y[I * ldy] = hsum256(ACC0) * xs[I];                                    \
        if (nr > 1) y[I * ldy + 1] = hsum256(ACC1) * xs[I];                    \
    }
    Q8_STORE(0, a00, a01) Q8_STORE(1, a10, a11) Q8_STORE(2, a20, a21) Q8_STORE(3, a30, a31)
#undef Q8_STORE
}

static void q8_block_dispatch(int mr, int nr, const int8_t *xq, int64_t ldx,
                              const float *xs, const int8_t *wq, int64_t ldw,
                              const uint16_t *ws, int64_t lds, int64_t nb,
                              float *y, int64_t ldy) {
#define Q8_CASE(MR, NR)                                                        \
    case (MR) * 4 + (NR):                                                      \
        q8_tile_block(MR, NR, xq, ldx, xs, wq, ldw, ws, lds, nb, y, ldy);      \
        break;
    switch (mr * 4 + nr) {
        Q8_CASE(1, 1) Q8_CASE(1, 2) Q8_CASE(2, 1) Q8_CASE(2, 2)
        Q8_CASE(3, 1) Q8_CASE(3, 2) Q8_CASE(4, 1) Q8_CASE(4, 2)
    default: break;
    }
#undef Q8_CASE
}

static void q8_block_blk_dispatch(int mr, int nr, const int8_t *xq, int64_t ldx,
                                  const float *xsb, int64_t ldxs, const int8_t *wq,
                                  int64_t ldw, const uint16_t *ws, int64_t lds,
                                  int64_t nb, float *y, int64_t ldy) {
#define Q8_CASE(MR, NR)                                                        \
    case (MR) * 4 + (NR):                                                      \
        q8_tile_block_blk(MR, NR, xq, ldx, xsb, ldxs, wq, ldw, ws, lds, nb, y, ldy); \
        break;
    switch (mr * 4 + nr) {
        Q8_CASE(1, 1) Q8_CASE(1, 2) Q8_CASE(2, 1) Q8_CASE(2, 2)
        Q8_CASE(3, 1) Q8_CASE(3, 2) Q8_CASE(4, 1) Q8_CASE(4, 2)
    default: break;
    }
#undef Q8_CASE
}

static void q8_row_blk_dispatch(int nr, const int8_t *xq, const float *xsb,
                                const int8_t *wq, int64_t ldw, const uint16_t *ws,
                                int64_t lds, int64_t nb, float *y) {
    switch (nr) {
    case 1: q8_tile_row_blk(1, xq, xsb, wq, ldw, ws, lds, nb, y); break;
    case 2: q8_tile_row_blk(2, xq, xsb, wq, ldw, ws, lds, nb, y); break;
    case 3: q8_tile_row_blk(3, xq, xsb, wq, ldw, ws, lds, nb, y); break;
    default: q8_tile_row_blk(4, xq, xsb, wq, ldw, ws, lds, nb, y); break;
    }
}

static void q8_row_dispatch(int nr, const int8_t *xq, float xs, const int8_t *wq,
                            int64_t ldw, const uint16_t *ws, int64_t lds,
                            int64_t nb, float *y) {
    switch (nr) {
    case 1: q8_tile_row(1, xq, xs, wq, ldw, ws, lds, nb, y); break;
    case 2: q8_tile_row(2, xq, xs, wq, ldw, ws, lds, nb, y); break;
    case 3: q8_tile_row(3, xq, xs, wq, ldw, ws, lds, nb, y); break;
    default: q8_tile_row(4, xq, xs, wq, ldw, ws, lds, nb, y); break;
    }
}

void little_range_q8(const wmat *w, const act_view *a, int64_t m0, int64_t m1,
                     int64_t n0, int64_t n1, float *y, int64_t ldy) {
    const int8_t *wq = (const int8_t *)w->d;
    const int64_t kp = little_q8_kp(w->k);
    const int64_t nb = kp / LITTLE_Q8_BLOCK;
    if (a->xsb) {
        const int64_t ldxs = a->ld / 128;
        if (m1 - m0 == 1) {
            for (int64_t n = n0; n < n1; n += Q8_NR)
                q8_row_blk_dispatch((int)min_i64(Q8_NR, n1 - n), a->xq + m0 * a->ld,
                                    a->xsb + m0 * ldxs, wq + n * kp, kp,
                                    w->s + n * nb, nb, nb, y + (n - n0));
            return;
        }
        for (int64_t n = n0; n < n1; n += 2) {
            int nr = (int)min_i64(2, n1 - n);
            for (int64_t m = m0; m < m1; m += Q8_MR) {
                int mr = (int)min_i64(Q8_MR, m1 - m);
                q8_block_blk_dispatch(mr, nr, a->xq + m * a->ld, a->ld,
                                      a->xsb + m * ldxs, ldxs, wq + n * kp, kp,
                                      w->s + n * nb, nb, nb,
                                      y + (m - m0) * ldy + (n - n0), ldy);
            }
        }
        return;
    }
    if (m1 - m0 == 1) {
        for (int64_t n = n0; n < n1; n += Q8_NR)
            q8_row_dispatch((int)min_i64(Q8_NR, n1 - n), a->xq + m0 * a->ld,
                            a->xs[m0], wq + n * kp, kp, w->s + n * nb, nb, nb,
                            y + (n - n0));
        return;
    }
    for (int64_t n = n0; n < n1; n += 2) {
        int nr = (int)min_i64(2, n1 - n);
        for (int64_t m = m0; m < m1; m += Q8_MR) {
            int mr = (int)min_i64(Q8_MR, m1 - m);
            q8_block_dispatch(mr, nr, a->xq + m * a->ld, a->ld, a->xs + m,
                              wq + n * kp, kp, w->s + n * nb, nb, nb,
                              y + (m - m0) * ldy + (n - n0), ldy);
        }
    }
}

#define Q8_NG 16
#define Q8_MBLK 64

/* Shared by the row and block scale entry points. */
static int q8_gemm_run(const act_view *av, int64_t m, const int8_t *wq,
                       const uint16_t *ws, int64_t n, int64_t k, float *y,
                       int threads) {
    if (m == 0 || n == 0) return 0;
    if (k == 0) {
        memset(y, 0, (size_t)(m * n) * sizeof(float));
        return 0;
    }
    const int nt = clamp_threads(threads);
    const wmat w = {LITTLE_FMT_Q8, wq, ws, n, k};
    const act_view a = *av;
    if (nt == 1) {
        for (int64_t m0 = 0; m0 < m; m0 += (m == 1 ? 1 : Q8_MBLK)) {
            int64_t m1 = m == 1 ? 1 : min_i64(m, m0 + Q8_MBLK);
            little_range_q8(&w, &a, m0, m1, 0, n, y + m0 * n, n);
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
            int64_t per = round_up_i64(ceil_div_i64(n, nth), Q8_NR);
            int64_t n0 = tid * per;
            int64_t n1 = min_i64(n, n0 + per);
            if (n0 < n) little_range_q8(&w, &a, 0, 1, n0, n1, y + n0, n);
        }
        return 0;
    }
    const int64_t ng = ceil_div_i64(n, Q8_NG);
    const int64_t nmb = ceil_div_i64(m, Q8_MBLK);
#pragma omp parallel for collapse(2) num_threads(nt) schedule(dynamic, 1)
    for (int64_t g = 0; g < ng; g++) {
        for (int64_t mb = 0; mb < nmb; mb++) {
            int64_t n0 = g * Q8_NG, n1 = min_i64(n, n0 + Q8_NG);
            int64_t m0 = mb * Q8_MBLK, m1 = min_i64(m, m0 + Q8_MBLK);
            little_range_q8(&w, &a, m0, m1, n0, n1, y + m0 * n + n0, n);
        }
    }
    return 0;
}

int little_q8_gemm_q(const int8_t *xq, const float *xs, int64_t m,
                     const int8_t *wq, const uint16_t *ws, int64_t n,
                     int64_t k, float *y, int threads) {
    if (!xq || !xs || !wq || !ws || !y || m < 0 || n < 0 || k < 0) return -1;
    const act_view a = {NULL, xq, xs, NULL, little_act_kp(k), NULL};
    return q8_gemm_run(&a, m, wq, ws, n, k, y, threads);
}

int little_q8_gemm_qb(const int8_t *xq, const float *xs, int64_t m,
                      const int8_t *wq, const uint16_t *ws, int64_t n,
                      int64_t k, float *y, int threads) {
    if (!xq || !xs || !wq || !ws || !y || m < 0 || n < 0 || k < 0) return -1;
    const act_view a = {NULL, xq, NULL, NULL, little_act_kp(k), xs};
    return q8_gemm_run(&a, m, wq, ws, n, k, y, threads);
}

int little_q8_gemm(const float *x, int64_t m, const int8_t *wq,
                   const uint16_t *ws, int64_t n, int64_t k, float *y,
                   int threads) {
    if (!x || !wq || !ws || !y || m < 0 || n < 0 || k < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (k == 0) {
        memset(y, 0, (size_t)(m * n) * sizeof(float));
        return 0;
    }
    const int64_t kpa = little_act_kp(k);
    size_t xq_bytes = (size_t)round_up_i64(m * kpa, 64);
    size_t bytes = xq_bytes + (size_t)round_up_i64(m * 4, 64);
    int owned;
    char *buf = (char *)little_scratch_get(bytes, &owned);
    if (!buf) return -2;
    int8_t *xq = (int8_t *)buf;
    float *xs = (float *)(buf + xq_bytes);
    little_act_quantize(x, m, k, xq, xs, NULL, threads);
    int rc = little_q8_gemm_q(xq, xs, m, wq, ws, n, k, y, threads);
    little_scratch_put(buf, owned);
    return rc;
}

int little_q8_gemm_b(const float *x, int64_t m, const int8_t *wq,
                     const uint16_t *ws, int64_t n, int64_t k, float *y,
                     int threads) {
    if (!x || !wq || !ws || !y || m < 0 || n < 0 || k < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (k == 0) {
        memset(y, 0, (size_t)(m * n) * sizeof(float));
        return 0;
    }
    const int64_t kpa = little_act_kp(k);
    size_t xq_bytes = (size_t)round_up_i64(m * kpa, 64);
    size_t bytes = xq_bytes + (size_t)round_up_i64(m * (kpa / 128) * 4, 64);
    int owned;
    char *buf = (char *)little_scratch_get(bytes, &owned);
    if (!buf) return -2;
    int8_t *xq = (int8_t *)buf;
    float *xs = (float *)(buf + xq_bytes);
    little_act_quantize_blk(x, m, k, xq, xs, threads);
    int rc = little_q8_gemm_qb(xq, xs, m, wq, ws, n, k, y, threads);
    little_scratch_put(buf, owned);
    return rc;
}

int little_q8_gemv(const float *x, const int8_t *wq, const uint16_t *ws,
                   int64_t n, int64_t k, float *y, int threads) {
    return little_q8_gemm(x, 1, wq, ws, n, k, y, threads);
}
