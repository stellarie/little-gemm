#include "common.h"

#define F32_NR 16
#define F32_MR 6
/* K chunk. Chunking below 1024 doubled the time at K=683 (measured): every
 * chunk after the first re-reads and re-adds the C tile. */
#define F32_KC 1024
#define F32_MB 96

int64_t little_f32_packed_floats(int64_t n, int64_t k) {
    return ceil_div_i64(n, F32_NR) * F32_NR * k;
}

void little_f32_pack(const float *w, int64_t n, int64_t k, float *out) {
    int64_t np = ceil_div_i64(n, F32_NR);
    for (int64_t p = 0; p < np; p++) {
        float *dst = out + p * F32_NR * k;
        for (int64_t j = 0; j < F32_NR; j++) {
            int64_t row = p * F32_NR + j;
            if (row < n) {
                const float *src = w + row * k;
                for (int64_t kk = 0; kk < k; kk++) dst[kk * F32_NR + j] = src[kk];
            } else {
                for (int64_t kk = 0; kk < k; kk++) dst[kk * F32_NR + j] = 0.0f;
            }
        }
    }
}

void little_f32_unpack(const float *packed, int64_t n, int64_t k, float *w) {
    for (int64_t row = 0; row < n; row++) {
        const float *src = packed + (row / F32_NR) * F32_NR * k + (row % F32_NR);
        for (int64_t kk = 0; kk < k; kk++) w[row * k + kk] = src[kk * F32_NR];
    }
}

/* mr x 16 microkernel. `accum` adds to C so K can run in chunks. */
INLINE void f32_ukr(int mr, const float *a, int64_t lda, const float *bp,
                    int64_t kc, float *c, int64_t ldc, int accum, int ncols) {
    __m256 acc0[F32_MR], acc1[F32_MR];
    for (int i = 0; i < F32_MR; i++) {
        acc0[i] = _mm256_setzero_ps();
        acc1[i] = _mm256_setzero_ps();
    }
    for (int64_t k = 0; k < kc; k++) {
        __m256 b0 = _mm256_loadu_ps(bp + k * F32_NR);
        __m256 b1 = _mm256_loadu_ps(bp + k * F32_NR + 8);
        for (int i = 0; i < mr; i++) {
            __m256 av = _mm256_broadcast_ss(a + i * lda + k);
            acc0[i] = _mm256_fmadd_ps(av, b0, acc0[i]);
            acc1[i] = _mm256_fmadd_ps(av, b1, acc1[i]);
        }
    }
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

static void f32_ukr_dispatch(int mr, const float *a, int64_t lda,
                             const float *bp, int64_t kc, float *c,
                             int64_t ldc, int accum, int ncols) {
    switch (mr) {
    case 1: f32_ukr(1, a, lda, bp, kc, c, ldc, accum, ncols); break;
    case 2: f32_ukr(2, a, lda, bp, kc, c, ldc, accum, ncols); break;
    case 3: f32_ukr(3, a, lda, bp, kc, c, ldc, accum, ncols); break;
    case 4: f32_ukr(4, a, lda, bp, kc, c, ldc, accum, ncols); break;
    case 5: f32_ukr(5, a, lda, bp, kc, c, ldc, accum, ncols); break;
    default: f32_ukr(6, a, lda, bp, kc, c, ldc, accum, ncols); break;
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
    for (int64_t p = n0 / F32_NR; p * F32_NR < n1; p++) {
        int ncols = (int)min_i64(F32_NR, n1 - p * F32_NR);
        const float *bp = wp + p * F32_NR * k;
        float *yp = y + (p * F32_NR - n0);
        if (m1 - m0 == 1) {
            f32_gemv_panel(a->xf + m0 * a->ld, bp, k, yp, ncols);
            continue;
        }
        for (int64_t kc0 = 0; kc0 < k; kc0 += F32_KC) {
            int64_t kc = min_i64(F32_KC, k - kc0);
            for (int64_t m = m0; m < m1; m += F32_MR) {
                int mr = (int)min_i64(F32_MR, m1 - m);
                f32_ukr_dispatch(mr, a->xf + m * a->ld + kc0, a->ld,
                                 bp + kc0 * F32_NR, kc, yp + (m - m0) * ldy,
                                 ldy, kc0 > 0, ncols);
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
    const act_view a = {x, NULL, NULL, NULL, k};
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
#pragma omp parallel for collapse(2) num_threads(nt) schedule(dynamic, 1)
    for (int64_t p = 0; p < np; p++) {
        for (int64_t mb = 0; mb < nmb; mb++) {
            int64_t m0 = mb * F32_MB;
            int64_t m1 = min_i64(m, m0 + F32_MB);
            int64_t n0 = p * F32_NR;
            little_range_f32(&w, &a, m0, m1, n0, min_i64(n, n0 + F32_NR),
                             y + m0 * n + n0, n);
        }
    }
    return 0;
}

int little_f32_gemv(const float *x, const float *wp, int64_t n, int64_t k,
                    float *y, int threads) {
    return little_f32_gemm(x, 1, wp, n, k, y, threads);
}
