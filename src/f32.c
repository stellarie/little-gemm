#include "common.h"

#define F32_NR 16
#define F32_MR 6
/* K chunk: 16 * 512 * 4 = 32 KB so one B-panel fits in 32 KB L1d. */
#define F32_KC 512
#define F32_MB 96

int64_t little_f32_packed_floats(int64_t n, int64_t k) {
    return ceil_div_i64(n, F32_NR) * F32_NR * k;
}

/* 8x8 transpose of row vectors, in place. */
INLINE void f32_tr8(__m256 r[8]) {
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

/* dst[c * ldd + r] = src[r * lds + c] for an 8x8 block. */
INLINE void f32_tr8_block(const float *src, int64_t lds, float *dst, int64_t ldd) {
    __m256 r[8];
    for (int i = 0; i < 8; i++) r[i] = _mm256_loadu_ps(src + i * lds);
    f32_tr8(r);
    for (int i = 0; i < 8; i++) _mm256_storeu_ps(dst + i * ldd, r[i]);
}

static void f32_pack_panel(const float *w, int64_t n, int64_t k, int64_t p, float *dst) {
    for (int g = 0; g < 2; g++) {
        const int64_t r0 = p * F32_NR + g * 8;
        int64_t kk = 0;
        if (r0 + 8 <= n)
            for (; kk + 8 <= k; kk += 8)
                f32_tr8_block(w + r0 * k + kk, k, dst + kk * F32_NR + g * 8, F32_NR);
        for (; kk < k; kk++)
            for (int64_t j = 0; j < 8; j++)
                dst[kk * F32_NR + g * 8 + j] = r0 + j < n ? w[(r0 + j) * k + kk] : 0.0f;
    }
}

static int clamp_work_threads(int threads, int64_t work) {
    int nt = clamp_threads(threads);
    if (work <= 1) return 1;
    return (int64_t)nt > work ? (int)work : nt;
}

void little_f32_pack(const float *w, int64_t n, int64_t k, float *out) {
    little_f32_pack_mt(w, n, k, out, 1);
}

void little_f32_pack_mt(const float *w, int64_t n, int64_t k, float *out, int threads) {
    const int64_t np = ceil_div_i64(n, F32_NR);
    const int nt = clamp_work_threads(threads, np);
#pragma omp parallel for num_threads(nt) schedule(static) if (nt > 1)
    for (int64_t p = 0; p < np; p++) f32_pack_panel(w, n, k, p, out + p * F32_NR * k);
}

/* Packs w.T. The source is [k][n], so each panel row is a contiguous slice. */
void little_f32_pack_t(const float *w, int64_t k, int64_t n, float *out, int threads) {
    const int64_t np = ceil_div_i64(n, F32_NR);
    const int nt = clamp_work_threads(threads, np);
#pragma omp parallel for num_threads(nt) schedule(static) if (nt > 1)
    for (int64_t p = 0; p < np; p++) {
        float *dst = out + p * F32_NR * k;
        const int64_t c0 = p * F32_NR;
        const int64_t nc = min_i64(F32_NR, n - c0);
        for (int64_t kk = 0; kk < k; kk++) {
            const float *src = w + kk * n + c0;
            float *d = dst + kk * F32_NR;
            if (nc == F32_NR) {
                _mm256_storeu_ps(d, _mm256_loadu_ps(src));
                _mm256_storeu_ps(d + 8, _mm256_loadu_ps(src + 8));
            } else {
                for (int64_t j = 0; j < F32_NR; j++) d[j] = j < nc ? src[j] : 0.0f;
            }
        }
    }
}

void little_f32_transpose(const float *src, int64_t rows, int64_t cols, float *dst,
                          int threads) {
    const int64_t nrb = ceil_div_i64(rows, 8);
    const int nt = clamp_work_threads(threads, nrb);
#pragma omp parallel for num_threads(nt) schedule(static) if (nt > 1)
    for (int64_t rb = 0; rb < nrb; rb++) {
        const int64_t r0 = rb * 8;
        const int64_t r1 = min_i64(rows, r0 + 8);
        int64_t c = 0;
        if (r1 - r0 == 8)
            for (; c + 8 <= cols; c += 8)
                f32_tr8_block(src + r0 * cols + c, cols, dst + c * rows + r0, rows);
        for (; c < cols; c++)
            for (int64_t r = r0; r < r1; r++) dst[c * rows + r] = src[r * cols + c];
    }
}

void little_f32_unpack(const float *packed, int64_t n, int64_t k, float *w) {
    for (int64_t row = 0; row < n; row++) {
        const float *src = packed + (row / F32_NR) * F32_NR * k + (row % F32_NR);
        for (int64_t kk = 0; kk < k; kk++) w[row * k + kk] = src[kk * F32_NR];
    }
}

/* Pack [mb0, mb1) x [kc0, kc0 + kc) of A into k-major mr-row micro-panels. */
static void f32_pack_a(const float *a, int64_t lda, int64_t m0, int64_t m1,
                       int64_t kc0, int64_t kc, float *ap) {
    for (int64_t m = m0; m < m1; m += F32_MR) {
        const int mr = (int)min_i64(F32_MR, m1 - m);
        float *dst = ap + (m - m0) * kc;
        for (int64_t k = 0; k < kc; k++) {
            for (int i = 0; i < mr; i++)
                dst[k * mr + i] = a[(m + i) * lda + kc0 + k];
        }
    }
}

/* mr x 16 microkernel. `ap` is k-major [kc][mr]. `accum` adds to C so K can run in chunks. */
INLINE void f32_ukr(int mr, const float *ap, const float *bp,
                    int64_t kc, float *c, int64_t ldc, int accum, int ncols) {
    __m256 acc0[F32_MR], acc1[F32_MR];
#pragma GCC unroll 6
    for (int i = 0; i < F32_MR; i++) {
        acc0[i] = _mm256_setzero_ps();
        acc1[i] = _mm256_setzero_ps();
    }
    for (int64_t k = 0; k < kc; k++) {
        __m256 b0 = _mm256_loadu_ps(bp + k * F32_NR);
        __m256 b1 = _mm256_loadu_ps(bp + k * F32_NR + 8);
        const float *ak = ap + k * mr;
#pragma GCC unroll 6
        for (int i = 0; i < mr; i++) {
            __m256 av = _mm256_broadcast_ss(ak + i);
            acc0[i] = _mm256_fmadd_ps(av, b0, acc0[i]);
            acc1[i] = _mm256_fmadd_ps(av, b1, acc1[i]);
        }
    }
    /* Unrolled so the accumulators stay in registers. A runtime index in the
     * epilogue made GCC spill all twelve to the stack on every K step. */
#pragma GCC unroll 6
    for (int i = 0; i < mr; i++) {
        float *cp = c + i * ldc;
        if (ncols == F32_NR) {
            if (accum) {
                acc0[i] = _mm256_add_ps(acc0[i], _mm256_loadu_ps(cp));
                acc1[i] = _mm256_add_ps(acc1[i], _mm256_loadu_ps(cp + 8));
            }
            _mm256_storeu_ps(cp, acc0[i]);
            _mm256_storeu_ps(cp + 8, acc1[i]);
        } else {
            float tmp[F32_NR];
            _mm256_storeu_ps(tmp, acc0[i]);
            _mm256_storeu_ps(tmp + 8, acc1[i]);
            for (int j = 0; j < ncols; j++) cp[j] = accum ? cp[j] + tmp[j] : tmp[j];
        }
    }
}

static void f32_ukr_dispatch(int mr, const float *ap, const float *bp,
                             int64_t kc, float *c, int64_t ldc, int accum,
                             int ncols) {
    switch (mr) {
    case 1: f32_ukr(1, ap, bp, kc, c, ldc, accum, ncols); break;
    case 2: f32_ukr(2, ap, bp, kc, c, ldc, accum, ncols); break;
    case 3: f32_ukr(3, ap, bp, kc, c, ldc, accum, ncols); break;
    case 4: f32_ukr(4, ap, bp, kc, c, ldc, accum, ncols); break;
    case 5: f32_ukr(5, ap, bp, kc, c, ldc, accum, ncols); break;
    default: f32_ukr(6, ap, bp, kc, c, ldc, accum, ncols); break;
    }
}

/* One row, one panel. Four K lanes give 8 independent FMA chains, enough to
 * cover the 4-cycle FMA latency on Zen 3. */
INLINE void f32_gemv_panel(const float *x, const float *bp, int64_t k, float *y,
                           int ncols) {
    __m256 a0[4], a1[4];
    for (int u = 0; u < 4; u++) {
        a0[u] = _mm256_setzero_ps();
        a1[u] = _mm256_setzero_ps();
    }
    int64_t kk = 0;
    for (; kk + 4 <= k; kk += 4) {
        for (int u = 0; u < 4; u++) {
            __m256 av = _mm256_broadcast_ss(x + kk + u);
            const float *b = bp + (kk + u) * F32_NR;
            a0[u] = _mm256_fmadd_ps(av, _mm256_loadu_ps(b), a0[u]);
            a1[u] = _mm256_fmadd_ps(av, _mm256_loadu_ps(b + 8), a1[u]);
        }
    }
    for (; kk < k; kk++) {
        __m256 av = _mm256_broadcast_ss(x + kk);
        const float *b = bp + kk * F32_NR;
        a0[0] = _mm256_fmadd_ps(av, _mm256_loadu_ps(b), a0[0]);
        a1[0] = _mm256_fmadd_ps(av, _mm256_loadu_ps(b + 8), a1[0]);
    }
    __m256 s0 = _mm256_add_ps(_mm256_add_ps(a0[0], a0[1]), _mm256_add_ps(a0[2], a0[3]));
    __m256 s1 = _mm256_add_ps(_mm256_add_ps(a1[0], a1[1]), _mm256_add_ps(a1[2], a1[3]));
    if (ncols == F32_NR) {
        _mm256_storeu_ps(y, s0);
        _mm256_storeu_ps(y + 8, s1);
    } else {
        float tmp[F32_NR];
        _mm256_storeu_ps(tmp, s0);
        _mm256_storeu_ps(tmp + 8, s1);
        for (int j = 0; j < ncols; j++) y[j] = tmp[j];
    }
}

void little_range_f32(const wmat *w, const act_view *a, int64_t m0, int64_t m1,
                      int64_t n0, int64_t n1, float *y, int64_t ldy) {
    const float *wp = (const float *)w->d;
    const int64_t k = w->k;
    if (m1 - m0 == 1) {
        for (int64_t p = n0 / F32_NR; p * F32_NR < n1; p++) {
            int ncols = (int)min_i64(F32_NR, n1 - p * F32_NR);
            f32_gemv_panel(a->xf + m0 * a->ld, wp + p * F32_NR * k, k,
                           y + (p * F32_NR - n0), ncols);
        }
        return;
    }
    /* K chunk outermost: one packed A block stays in L2 while every panel reads it. */
    float ap[F32_MB * F32_KC] __attribute__((aligned(64)));
    for (int64_t mb0 = m0; mb0 < m1; mb0 += F32_MB) {
        const int64_t mb1 = min_i64(m1, mb0 + F32_MB);
        for (int64_t kc0 = 0; kc0 < k; kc0 += F32_KC) {
            const int64_t kc = min_i64(F32_KC, k - kc0);
            f32_pack_a(a->xf, a->ld, mb0, mb1, kc0, kc, ap);
            for (int64_t p = n0 / F32_NR; p * F32_NR < n1; p++) {
                int ncols = (int)min_i64(F32_NR, n1 - p * F32_NR);
                const float *bp = wp + p * F32_NR * k + kc0 * F32_NR;
                float *yp = y + (p * F32_NR - n0);
                for (int64_t m = mb0; m < mb1; m += F32_MR) {
                    int mr = (int)min_i64(F32_MR, mb1 - m);
                    f32_ukr_dispatch(mr, ap + (m - mb0) * kc, bp, kc,
                                     yp + (m - m0) * ldy, ldy, kc0 > 0, ncols);
                }
            }
        }
    }
}

int little_f32_gemm(const float *x, int64_t m, const float *wp, int64_t n,
                    int64_t k, float *y, int threads) {
    if (!x || !wp || !y || m < 0 || n < 0 || k < 0) return -1;
    if (m == 0 || n == 0) return 0;
    if (k == 0) {
        memset(y, 0, (size_t)(m * n) * sizeof(float));
        return 0;
    }
    const int nt = clamp_threads(threads);
    const wmat w = {LITTLE_FMT_F32, wp, NULL, n, k};
    const act_view a = {x, NULL, NULL, NULL, k, NULL};
    const int64_t np = ceil_div_i64(n, F32_NR);
    /* One thread skips OpenMP: a parallel region costs about 3 us even then. */
    if (nt == 1) {
        for (int64_t m0 = 0; m0 < m; m0 += (m == 1 ? 1 : F32_MB)) {
            int64_t m1 = m == 1 ? 1 : min_i64(m, m0 + F32_MB);
            little_range_f32(&w, &a, m0, m1, 0, n, y + m0 * n, n);
        }
        return 0;
    }
    if (m == 1) {
#pragma omp parallel for num_threads(nt) schedule(static)
        for (int64_t p = 0; p < np; p++)
            little_range_f32(&w, &a, 0, 1, p * F32_NR, min_i64(n, p * F32_NR + F32_NR),
                             y + p * F32_NR, n);
        return 0;
    }
    const int64_t nmb = ceil_div_i64(m, F32_MB);
    /* A panel group shares one A block through L2. Keep about 4 items per thread. */
    int64_t ng = min_i64(np, ceil_div_i64(4 * nt, nmb));
    const int64_t gp = ceil_div_i64(np, ng);
    ng = ceil_div_i64(np, gp);
#pragma omp parallel for collapse(2) num_threads(nt) schedule(dynamic, 1)
    for (int64_t g = 0; g < ng; g++) {
        for (int64_t mb = 0; mb < nmb; mb++) {
            int64_t m0 = mb * F32_MB;
            int64_t m1 = min_i64(m, m0 + F32_MB);
            int64_t n0 = g * gp * F32_NR;
            int64_t n1 = min_i64(n, n0 + gp * F32_NR);
            little_range_f32(&w, &a, m0, m1, n0, n1, y + m0 * n + n0, n);
        }
    }
    return 0;
}

int little_f32_gemv(const float *x, const float *wp, int64_t n, int64_t k,
                    float *y, int threads) {
    return little_f32_gemm(x, 1, wp, n, k, y, threads);
}
