#include "common.h"

#define MOE_MBLK 64
#define MOE_TILE 16

int64_t little_matrix_bytes(int fmt, int64_t n, int64_t k) {
    switch (fmt) {
    case LITTLE_FMT_F32: return ceil_div_i64(n, 16) * 16 * k * 4;
    case LITTLE_FMT_Q8: return n * little_q8_kp(k);
    case LITTLE_FMT_T2: return n * little_t2_kp(k) / 4;
    default: return -1;
    }
}

int64_t little_scale_bytes(int fmt, int64_t n, int64_t k) {
    switch (fmt) {
    case LITTLE_FMT_F32: return 0;
    case LITTLE_FMT_Q8: return n * (little_q8_kp(k) / LITTLE_Q8_BLOCK) * 2;
    case LITTLE_FMT_T2: return n * (little_t2_kp(k) / LITTLE_T2_BLOCK) * 2;
    default: return -1;
    }
}

void little_range(const wmat *w, const act_view *a, int64_t m0, int64_t m1,
                  int64_t n0, int64_t n1, float *y, int64_t ldy) {
    switch (w->fmt) {
    case LITTLE_FMT_F32: little_range_f32(w, a, m0, m1, n0, n1, y, ldy); break;
    case LITTLE_FMT_Q8: little_range_q8(w, a, m0, m1, n0, n1, y, ldy); break;
    default: little_range_t2(w, a, m0, m1, n0, n1, y, ldy); break;
    }
}

typedef struct {
    int64_t e, m0, m1;
} moe_block;

typedef struct {
    int fmt, quantized;
    const float *x;
    float *y;
    int64_t t, h, f, topk, slots, hpa, fpa;
    int64_t gu_bytes, gu_sbytes, d_bytes, d_sbytes;
    int64_t nblk, nft, nht;
    const float *gate_w;
    const void *wg, *wu, *wd;
    const uint16_t *wg_s, *wu_s, *wd_s;
    int32_t *pos2slot, *slot2pos;
    moe_block *blocks;
    float *xgf, *xgs, *hb, *hs, *yb;
    int8_t *xgq, *hq;
    int32_t *xgb, *hbs;
    act_view xv, hv;
} moe_ctx;

typedef struct {
    char *base;
    size_t off;
} carver;

static void *carve(carver *c, size_t bytes) {
    void *p = c->base ? c->base + c->off : NULL;
    c->off += (bytes + 63) & ~(size_t)63;
    return p;
}

INLINE void swiglu16(const float *g, const float *u, float *out, int nvalid) {
    const __m256 neg_one = _mm256_set1_ps(-1.0f);
    const __m256 one = _mm256_set1_ps(1.0f);
    float tmp[16];
    for (int c = 0; c < 16; c += 8) {
        __m256 gv = _mm256_loadu_ps(g + c);
        __m256 e = exp256_ps(_mm256_mul_ps(gv, neg_one));
        __m256 silu = _mm256_div_ps(gv, _mm256_add_ps(one, e));
        _mm256_storeu_ps(tmp + c, _mm256_mul_ps(silu, _mm256_loadu_ps(u + c)));
    }
    for (int c = 0; c < nvalid; c++) out[c] = tmp[c];
}

/* Phase A: gather row p in expert order. */
static void moe_gather(const moe_ctx *c, int64_t p) {
    const float *src = c->x + (int64_t)(c->pos2slot[p] / c->topk) * c->h;
    if (c->quantized)
        little_quantize_row(src, c->h, c->hpa, c->xgq + p * c->hpa, c->xgs + p,
                            c->xgb ? c->xgb + p * (c->hpa / 128) : NULL);
    else
        memcpy(c->xgf + p * c->h, src, (size_t)c->h * sizeof(float));
}

/* Phase B: gate and up for one F tile, then SwiGLU. */
static void moe_gate_up(const moe_ctx *c, int64_t it) {
    const moe_block bk = c->blocks[it / c->nft];
    const int64_t fe = (it % c->nft) * MOE_TILE;
    const int64_t fn = min_i64(MOE_TILE, c->f - fe);
    const wmat g = {c->fmt, (const char *)c->wg + bk.e * c->gu_bytes,
                    c->wg_s ? (const uint16_t *)((const char *)c->wg_s + bk.e * c->gu_sbytes) : NULL,
                    c->f, c->h};
    const wmat u = {c->fmt, (const char *)c->wu + bk.e * c->gu_bytes,
                    c->wu_s ? (const uint16_t *)((const char *)c->wu_s + bk.e * c->gu_sbytes) : NULL,
                    c->f, c->h};
    float gt[MOE_MBLK * MOE_TILE], ut[MOE_MBLK * MOE_TILE];
    const int64_t rows = bk.m1 - bk.m0;
    memset(gt, 0, (size_t)(rows * MOE_TILE) * sizeof(float));
    memset(ut, 0, (size_t)(rows * MOE_TILE) * sizeof(float));
    little_range(&g, &c->xv, bk.m0, bk.m1, fe, fe + fn, gt, MOE_TILE);
    little_range(&u, &c->xv, bk.m0, bk.m1, fe, fe + fn, ut, MOE_TILE);
    for (int64_t r = 0; r < rows; r++)
        swiglu16(gt + r * MOE_TILE, ut + r * MOE_TILE,
                 c->hb + (bk.m0 + r) * c->f + fe, (int)fn);
}

/* Phase C: quantize hidden row p. */
static void moe_quant_h(const moe_ctx *c, int64_t p) {
    little_quantize_row(c->hb + p * c->f, c->f, c->fpa, c->hq + p * c->fpa,
                        c->hs + p, c->hbs ? c->hbs + p * (c->fpa / 128) : NULL);
}

/* Phase D: down projection of one H tile. */
static void moe_down(const moe_ctx *c, int64_t it) {
    const moe_block bk = c->blocks[it / c->nht];
    const int64_t n0 = (it % c->nht) * MOE_TILE;
    const int64_t n1 = min_i64(c->h, n0 + MOE_TILE);
    const wmat d = {c->fmt, (const char *)c->wd + bk.e * c->d_bytes,
                    c->wd_s ? (const uint16_t *)((const char *)c->wd_s + bk.e * c->d_sbytes) : NULL,
                    c->h, c->f};
    little_range(&d, &c->hv, bk.m0, bk.m1, n0, n1, c->yb + bk.m0 * c->h + n0, c->h);
}

/* Phase E: combine experts of one token, fixed order. */
static void moe_combine(const moe_ctx *c, int64_t ti) {
    float *out = c->y + ti * c->h;
    for (int64_t i = 0; i < c->h; i++) out[i] = 0.0f;
    for (int64_t j = 0; j < c->topk; j++) {
        const int64_t s = ti * c->topk + j;
        const float gwt = c->gate_w ? c->gate_w[s] : 1.0f;
        const float *src = c->yb + (int64_t)c->slot2pos[s] * c->h;
        const __m256 gv = _mm256_set1_ps(gwt);
        int64_t i = 0;
        for (; i + 8 <= c->h; i += 8)
            _mm256_storeu_ps(out + i, _mm256_fmadd_ps(gv, _mm256_loadu_ps(src + i),
                                                      _mm256_loadu_ps(out + i)));
        for (; i < c->h; i++) out[i] = fmaf(gwt, src[i], out[i]);
    }
}

int little_moe_grouped(int fmt, const float *x, int64_t t, int64_t h,
                       int64_t f, int64_t e, int64_t topk,
                       const int32_t *expert_idx, const float *gate_w,
                       const void *wg, const uint16_t *wg_s, const void *wu,
                       const uint16_t *wu_s, const void *wd,
                       const uint16_t *wd_s, float *y, int threads) {
    if (fmt < LITTLE_FMT_F32 || fmt > LITTLE_FMT_T2) return -1;
    if (!x || !expert_idx || !wg || !wu || !wd || !y) return -1;
    if (fmt != LITTLE_FMT_F32 && (!wg_s || !wu_s || !wd_s)) return -1;
    if (t < 0 || h <= 0 || f <= 0 || e <= 0 || topk <= 0 || topk > e) return -1;
    if (t == 0) return 0;
    const int64_t slots = t * topk;
    for (int64_t s = 0; s < slots; s++)
        if (expert_idx[s] < 0 || expert_idx[s] >= e) return -1;

    const int nt = clamp_threads(threads);
    const int quantized = fmt != LITTLE_FMT_F32;
    const int need_bs = fmt == LITTLE_FMT_T2;
    moe_ctx c;
    memset(&c, 0, sizeof c);
    c.fmt = fmt;
    c.quantized = quantized;
    c.x = x;
    c.y = y;
    c.t = t;
    c.h = h;
    c.f = f;
    c.topk = topk;
    c.slots = slots;
    c.hpa = little_act_kp(h);
    c.fpa = little_act_kp(f);
    c.gu_bytes = little_matrix_bytes(fmt, f, h);
    c.gu_sbytes = little_scale_bytes(fmt, f, h);
    c.d_bytes = little_matrix_bytes(fmt, h, f);
    c.d_sbytes = little_scale_bytes(fmt, h, f);
    c.nft = ceil_div_i64(f, MOE_TILE);
    c.nht = ceil_div_i64(h, MOE_TILE);
    c.gate_w = gate_w;
    c.wg = wg; c.wu = wu; c.wd = wd;
    c.wg_s = wg_s; c.wu_s = wu_s; c.wd_s = wd_s;
    const int64_t max_blocks = e + slots / MOE_MBLK + 1;

    /* Pass 0 sizes the scratch. Pass 1 assigns pointers. */
    carver cv = {NULL, 0};
    void *buf = NULL;
    int owned = 0;
    int32_t *cnt = NULL, *off = NULL, *fill = NULL;
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) {
            buf = little_scratch_get(cv.off, &owned);
            if (!buf) return -2;
            cv.base = (char *)buf;
            cv.off = 0;
        }
        cnt = carve(&cv, (size_t)e * 4);
        off = carve(&cv, (size_t)(e + 1) * 4);
        fill = carve(&cv, (size_t)e * 4);
        c.pos2slot = carve(&cv, (size_t)slots * 4);
        c.slot2pos = carve(&cv, (size_t)slots * 4);
        c.blocks = carve(&cv, (size_t)max_blocks * sizeof(moe_block));
        c.xgf = quantized ? NULL : carve(&cv, (size_t)(slots * h) * 4);
        c.xgq = quantized ? carve(&cv, (size_t)(slots * c.hpa)) : NULL;
        c.xgs = quantized ? carve(&cv, (size_t)slots * 4) : NULL;
        c.xgb = need_bs ? carve(&cv, (size_t)(slots * c.hpa / 128) * 4) : NULL;
        c.hb = carve(&cv, (size_t)(slots * f) * 4);
        c.hq = quantized ? carve(&cv, (size_t)(slots * c.fpa)) : NULL;
        c.hs = quantized ? carve(&cv, (size_t)slots * 4) : NULL;
        c.hbs = need_bs ? carve(&cv, (size_t)(slots * c.fpa / 128) * 4) : NULL;
        c.yb = carve(&cv, (size_t)(slots * h) * 4);
    }

    /* Stable counting sort by expert. */
    memset(cnt, 0, (size_t)e * 4);
    for (int64_t s = 0; s < slots; s++) cnt[expert_idx[s]]++;
    off[0] = 0;
    for (int64_t i = 0; i < e; i++) off[i + 1] = off[i] + cnt[i];
    for (int64_t i = 0; i < e; i++) fill[i] = off[i];
    for (int64_t s = 0; s < slots; s++) {
        int32_t p = fill[expert_idx[s]]++;
        c.pos2slot[p] = (int32_t)s;
        c.slot2pos[s] = p;
    }
    for (int64_t i = 0; i < e; i++)
        for (int64_t m0 = off[i]; m0 < off[i + 1]; m0 += MOE_MBLK) {
            c.blocks[c.nblk].e = i;
            c.blocks[c.nblk].m0 = m0;
            c.blocks[c.nblk].m1 = min_i64(off[i + 1], m0 + MOE_MBLK);
            c.nblk++;
        }

    if (quantized) {
        c.xv = (act_view){NULL, c.xgq, c.xgs, c.xgb, c.hpa, NULL};
        c.hv = (act_view){NULL, c.hq, c.hs, c.hbs, c.fpa, NULL};
    } else {
        c.xv = (act_view){c.xgf, NULL, NULL, NULL, h, NULL};
        c.hv = (act_view){c.hb, NULL, NULL, NULL, f, NULL};
    }
    const int64_t n_gu = c.nblk * c.nft;
    const int64_t n_dn = c.nblk * c.nht;

    if (nt == 1) {
        for (int64_t p = 0; p < slots; p++) moe_gather(&c, p);
        for (int64_t it = 0; it < n_gu; it++) moe_gate_up(&c, it);
        if (quantized)
            for (int64_t p = 0; p < slots; p++) moe_quant_h(&c, p);
        for (int64_t it = 0; it < n_dn; it++) moe_down(&c, it);
        for (int64_t ti = 0; ti < t; ti++) moe_combine(&c, ti);
    } else {
        /* One region. Each omp for ends in a barrier. */
#pragma omp parallel num_threads(nt)
        {
#pragma omp for schedule(static)
            for (int64_t p = 0; p < slots; p++) moe_gather(&c, p);
#pragma omp for schedule(dynamic, 1)
            for (int64_t it = 0; it < n_gu; it++) moe_gate_up(&c, it);
            if (quantized) {
#pragma omp for schedule(static)
                for (int64_t p = 0; p < slots; p++) moe_quant_h(&c, p);
            }
#pragma omp for schedule(dynamic, 1)
            for (int64_t it = 0; it < n_dn; it++) moe_down(&c, it);
#pragma omp for schedule(static)
            for (int64_t ti = 0; ti < t; ti++) moe_combine(&c, ti);
        }
    }
    little_scratch_put(buf, owned);
    return 0;
}
