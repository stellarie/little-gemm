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
    float *gsave, *usave;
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
    if (fn < MOE_TILE) {
        memset(gt, 0, (size_t)(rows * MOE_TILE) * sizeof(float));
        memset(ut, 0, (size_t)(rows * MOE_TILE) * sizeof(float));
    }
    little_range(&g, &c->xv, bk.m0, bk.m1, fe, fe + fn, gt, MOE_TILE);
    little_range(&u, &c->xv, bk.m0, bk.m1, fe, fe + fn, ut, MOE_TILE);
    for (int64_t r = 0; r < rows; r++) {
        swiglu16(gt + r * MOE_TILE, ut + r * MOE_TILE,
                 c->hb + (bk.m0 + r) * c->f + fe, (int)fn);
        if (c->gsave) {
            memcpy(c->gsave + (bk.m0 + r) * c->f + fe, gt + r * MOE_TILE,
                   (size_t)fn * sizeof(float));
            memcpy(c->usave + (bk.m0 + r) * c->f + fe, ut + r * MOE_TILE,
                   (size_t)fn * sizeof(float));
        }
    }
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

typedef struct {
    float *g, *u, *yb;
    int32_t *slot2pos;
} moe_save;

static int moe_run(int fmt, const float *x, int64_t t, int64_t h,
                   int64_t f, int64_t e, int64_t topk,
                   const int32_t *expert_idx, const float *gate_w,
                   const void *wg, const uint16_t *wg_s, const void *wu,
                   const uint16_t *wu_s, const void *wd,
                   const uint16_t *wd_s, float *y, int threads,
                   const moe_save *sv) {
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
    if (sv) {
        c.gsave = sv->g;
        c.usave = sv->u;
        c.yb = sv->yb;
        c.slot2pos = sv->slot2pos;
    }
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
        if (!sv) c.slot2pos = carve(&cv, (size_t)slots * 4);
        c.blocks = carve(&cv, (size_t)max_blocks * sizeof(moe_block));
        c.xgf = quantized ? NULL : carve(&cv, (size_t)(slots * h) * 4);
        c.xgq = quantized ? carve(&cv, (size_t)(slots * c.hpa)) : NULL;
        c.xgs = quantized ? carve(&cv, (size_t)slots * 4) : NULL;
        c.xgb = need_bs ? carve(&cv, (size_t)(slots * c.hpa / 128) * 4) : NULL;
        c.hb = carve(&cv, (size_t)(slots * f) * 4);
        c.hq = quantized ? carve(&cv, (size_t)(slots * c.fpa)) : NULL;
        c.hs = quantized ? carve(&cv, (size_t)slots * 4) : NULL;
        c.hbs = need_bs ? carve(&cv, (size_t)(slots * c.fpa / 128) * 4) : NULL;
        if (!sv) c.yb = carve(&cv, (size_t)(slots * h) * 4);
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

int little_moe_grouped(int fmt, const float *x, int64_t t, int64_t h,
                       int64_t f, int64_t e, int64_t topk,
                       const int32_t *expert_idx, const float *gate_w,
                       const void *wg, const uint16_t *wg_s, const void *wu,
                       const uint16_t *wu_s, const void *wd,
                       const uint16_t *wd_s, float *y, int threads) {
    return moe_run(fmt, x, t, h, f, e, topk, expert_idx, gate_w, wg, wg_s, wu,
                   wu_s, wd, wd_s, y, threads, NULL);
}

int little_moe_grouped_save(const float *x, int64_t t, int64_t h, int64_t f,
                            int64_t e, int64_t topk, const int32_t *expert_idx,
                            const float *gate_w, const float *wg,
                            const float *wu, const float *wd, float *y,
                            float *g, float *u, float *yb, int32_t *slot2pos,
                            int threads) {
    if (!g || !u || !yb || !slot2pos) return -1;
    const moe_save sv = {g, u, yb, slot2pos};
    return moe_run(LITTLE_FMT_F32, x, t, h, f, e, topk, expert_idx, gate_w, wg,
                   NULL, wu, NULL, wd, NULL, y, threads, &sv);
}

#define MOE_MR 6

typedef struct {
    int64_t t, h, f, e, topk, slots, nblk, nft, nht;
    int64_t gt_stride, dt_stride;
    const float *x, *gate_w, *g, *u, *yb, *dy;
    const float *wg_t, *wu_t, *wd_t;
    const int32_t *slot2pos, *off, *active_e;
    float *dx, *dgate_w;
    int32_t *pos2slot;
    moe_block *blocks;
    float *xg, *dyb, *dg, *du, *hid, *dxs;
    act_view dybv, dgv, duv;
} moe_bctx;

INLINE float dot_row(const float *a, const float *b, int64_t n) {
    __m256 acc = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    float s = hsum256(acc);
    for (; i < n; i++) s = fmaf(a[i], b[i], s);
    return s;
}

/* Phase A: gather x and scaled dy in expert order, then d gate_w. */
static void moe_bwd_gather(const moe_bctx *c, int64_t p) {
    const int64_t s = c->pos2slot[p];
    const int64_t ti = s / c->topk;
    const float *dyr = c->dy + ti * c->h;
    float *dst = c->dyb + p * c->h;
    const float gwt = c->gate_w[s];
    const __m256 gv = _mm256_set1_ps(gwt);
    memcpy(c->xg + p * c->h, c->x + ti * c->h, (size_t)c->h * sizeof(float));
    int64_t i = 0;
    for (; i + 8 <= c->h; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(gv, _mm256_loadu_ps(dyr + i)));
    for (; i < c->h; i++) dst[i] = gwt * dyr[i];
    c->dgate_w[s] = dot_row(dyr, c->yb + p * c->h, c->h);
}

/* dg = dh * u * silu'(g), du = dh * silu(g), hid = silu(g) * u. */
INLINE void swiglu_bwd16(const float *g, const float *u, const float *dh,
                         float *dg, float *du, float *hid) {
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 neg_one = _mm256_set1_ps(-1.0f);
    for (int c = 0; c < 16; c += 8) {
        const __m256 gv = _mm256_loadu_ps(g + c);
        const __m256 uv = _mm256_loadu_ps(u + c);
        const __m256 dv = _mm256_loadu_ps(dh + c);
        const __m256 den = _mm256_add_ps(one, exp256_ps(_mm256_mul_ps(gv, neg_one)));
        const __m256 sig = _mm256_div_ps(one, den);
        const __m256 silu = _mm256_div_ps(gv, den);
        const __m256 slope = _mm256_mul_ps(
            sig, _mm256_fmadd_ps(gv, _mm256_sub_ps(one, sig), one));
        _mm256_storeu_ps(hid + c, _mm256_mul_ps(silu, uv));
        _mm256_storeu_ps(du + c, _mm256_mul_ps(dv, silu));
        _mm256_storeu_ps(dg + c, _mm256_mul_ps(_mm256_mul_ps(dv, uv), slope));
    }
}

/* Phase B: dh for one F tile through Down^T, then the SwiGLU backward. */
static void moe_bwd_hidden(const moe_bctx *c, int64_t it) {
    const moe_block bk = c->blocks[it / c->nft];
    const int64_t fe = (it % c->nft) * MOE_TILE;
    const int64_t fn = min_i64(MOE_TILE, c->f - fe);
    const wmat d = {LITTLE_FMT_F32, c->wd_t + bk.e * c->dt_stride, NULL, c->f, c->h};
    float dh[MOE_MBLK * MOE_TILE];
    const int64_t rows = bk.m1 - bk.m0;
    if (fn < MOE_TILE)
        memset(dh, 0, (size_t)(rows * MOE_TILE) * sizeof(float));
    little_range(&d, &c->dybv, bk.m0, bk.m1, fe, fe + fn, dh, MOE_TILE);
    if (fn == MOE_TILE) {
        for (int64_t r = 0; r < rows; r++) {
            const int64_t base = (bk.m0 + r) * c->f + fe;
            swiglu_bwd16(c->g + base, c->u + base, dh + r * MOE_TILE,
                         c->dg + base, c->du + base, c->hid + base);
        }
    } else {
        for (int64_t r = 0; r < rows; r++) {
            const int64_t base = (bk.m0 + r) * c->f + fe;
            float gt[MOE_TILE] = {0}, ut[MOE_TILE] = {0};
            float dgt[MOE_TILE], dut[MOE_TILE], ht[MOE_TILE];
            memcpy(gt, c->g + base, (size_t)fn * sizeof(float));
            memcpy(ut, c->u + base, (size_t)fn * sizeof(float));
            swiglu_bwd16(gt, ut, dh + r * MOE_TILE, dgt, dut, ht);
            memcpy(c->dg + base, dgt, (size_t)fn * sizeof(float));
            memcpy(c->du + base, dut, (size_t)fn * sizeof(float));
            memcpy(c->hid + base, ht, (size_t)fn * sizeof(float));
        }
    }
}

/* Phase C: dx of every slot for one H tile, Gate^T dg plus Up^T du. */
static void moe_bwd_input(const moe_bctx *c, int64_t it) {
    const moe_block bk = c->blocks[it / c->nht];
    const int64_t n0 = (it % c->nht) * MOE_TILE;
    const int64_t nn = min_i64(MOE_TILE, c->h - n0);
    const wmat wg = {LITTLE_FMT_F32, c->wg_t + bk.e * c->gt_stride, NULL, c->h, c->f};
    const wmat wu = {LITTLE_FMT_F32, c->wu_t + bk.e * c->gt_stride, NULL, c->h, c->f};
    float ta[MOE_MBLK * MOE_TILE], tb[MOE_MBLK * MOE_TILE];
    const int64_t rows = bk.m1 - bk.m0;
    if (nn < MOE_TILE) {
        memset(ta, 0, (size_t)(rows * MOE_TILE) * sizeof(float));
        memset(tb, 0, (size_t)(rows * MOE_TILE) * sizeof(float));
    }
    little_range(&wg, &c->dgv, bk.m0, bk.m1, n0, n0 + nn, ta, MOE_TILE);
    little_range(&wu, &c->duv, bk.m0, bk.m1, n0, n0 + nn, tb, MOE_TILE);
    for (int64_t r = 0; r < rows; r++) {
        float *dst = c->dxs + (bk.m0 + r) * c->h + n0;
        for (int64_t i = 0; i < nn; i++)
            dst[i] = ta[r * MOE_TILE + i] + tb[r * MOE_TILE + i];
    }
}

/* Phase D: sum the slots of one token, fixed slot order. */
static void moe_bwd_combine(const moe_bctx *c, int64_t ti) {
    float *out = c->dx + ti * c->h;
    for (int64_t i = 0; i < c->h; i++) out[i] = 0.0f;
    for (int64_t j = 0; j < c->topk; j++) {
        const float *src = c->dxs + (int64_t)c->slot2pos[ti * c->topk + j] * c->h;
        int64_t i = 0;
        for (; i + 8 <= c->h; i += 8)
            _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(out + i),
                                                    _mm256_loadu_ps(src + i)));
        for (; i < c->h; i++) out[i] += src[i];
    }
}

/* out[mr][ncols] = sum over p of a[p][i] * b[p][j]. Sum order is p ascending. */
INLINE void moe_outer_ukr(int mr, const float *a, int64_t lda, const float *b,
                          int64_t ldb, int64_t rows, float *out, int64_t ldo,
                          int ncols) {
    __m256 acc0[MOE_MR], acc1[MOE_MR];
#pragma GCC unroll 6
    for (int i = 0; i < MOE_MR; i++) {
        acc0[i] = _mm256_setzero_ps();
        acc1[i] = _mm256_setzero_ps();
    }
    if (ncols == MOE_TILE) {
        for (int64_t p = 0; p < rows; p++) {
            const __m256 b0 = _mm256_loadu_ps(b + p * ldb);
            const __m256 b1 = _mm256_loadu_ps(b + p * ldb + 8);
#pragma GCC unroll 6
            for (int i = 0; i < mr; i++) {
                const __m256 av = _mm256_broadcast_ss(a + p * lda + i);
                acc0[i] = _mm256_fmadd_ps(av, b0, acc0[i]);
                acc1[i] = _mm256_fmadd_ps(av, b1, acc1[i]);
            }
        }
    } else {
        const __m256i lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i lim = _mm256_set1_epi32(ncols);
        const __m256i m0 = _mm256_cmpgt_epi32(lim, lane);
        const __m256i m1 = _mm256_cmpgt_epi32(lim, _mm256_add_epi32(lane, _mm256_set1_epi32(8)));
        for (int64_t p = 0; p < rows; p++) {
            const __m256 b0 = _mm256_maskload_ps(b + p * ldb, m0);
            const __m256 b1 = _mm256_maskload_ps(b + p * ldb + 8, m1);
#pragma GCC unroll 6
            for (int i = 0; i < mr; i++) {
                const __m256 av = _mm256_broadcast_ss(a + p * lda + i);
                acc0[i] = _mm256_fmadd_ps(av, b0, acc0[i]);
                acc1[i] = _mm256_fmadd_ps(av, b1, acc1[i]);
            }
        }
    }
#pragma GCC unroll 6
    for (int i = 0; i < mr; i++) {
        float *cp = out + i * ldo;
        if (ncols == MOE_TILE) {
            _mm256_storeu_ps(cp, acc0[i]);
            _mm256_storeu_ps(cp + 8, acc1[i]);
        } else {
            float tmp[MOE_TILE];
            _mm256_storeu_ps(tmp, acc0[i]);
            _mm256_storeu_ps(tmp + 8, acc1[i]);
            for (int j = 0; j < ncols; j++) cp[j] = tmp[j];
        }
    }
}

static void moe_outer_dispatch(int mr, const float *a, int64_t lda,
                               const float *b, int64_t ldb, int64_t rows,
                               float *out, int64_t ldo, int ncols) {
    switch (mr) {
    case 1: moe_outer_ukr(1, a, lda, b, ldb, rows, out, ldo, ncols); break;
    case 2: moe_outer_ukr(2, a, lda, b, ldb, rows, out, ldo, ncols); break;
    case 3: moe_outer_ukr(3, a, lda, b, ldb, rows, out, ldo, ncols); break;
    case 4: moe_outer_ukr(4, a, lda, b, ldb, rows, out, ldo, ncols); break;
    case 5: moe_outer_ukr(5, a, lda, b, ldb, rows, out, ldo, ncols); break;
    default: moe_outer_ukr(6, a, lda, b, ldb, rows, out, ldo, ncols); break;
    }
}

/* Phase E: one tile of dW[e] = A^T B over the rows of an active expert e. */
static void moe_bwd_weight(const moe_bctx *c, const float *a, int64_t lda,
                           const float *b, int64_t ldb, int64_t nr, int64_t nc,
                           float *dw, int64_t it) {
    const int64_t nrt = ceil_div_i64(nr, MOE_MR);
    const int64_t ncp = ceil_div_i64(nc, MOE_TILE);
    const int64_t e = c->active_e[it / (nrt * ncp)];
    const int64_t rt = it % (nrt * ncp) / ncp;
    const int64_t r0 = rt * MOE_MR;
    const int64_t c0 = it % ncp * MOE_TILE;
    const int64_t p0 = c->off[e];
    moe_outer_dispatch((int)min_i64(MOE_MR, nr - r0), a + p0 * lda + r0, lda,
                       b + p0 * ldb + c0, ldb, c->off[e + 1] - p0,
                       dw + (e * nr + r0) * nc + c0, nc,
                       (int)min_i64(MOE_TILE, nc - c0));
}

int little_moe_grouped_bwd(const float *x, int64_t t, int64_t h, int64_t f,
                           int64_t e, int64_t topk, const int32_t *expert_idx,
                           const float *gate_w, const int32_t *slot2pos,
                           const float *g, const float *u, const float *yb,
                           const float *wg_t, const float *wu_t,
                           const float *wd_t, const float *dy, float *dx,
                           float *dwg, float *dwu, float *dwd, float *dgate_w,
                           int threads) {
    if (!x || !expert_idx || !gate_w || !slot2pos || !g || !u || !yb) return -1;
    if (!wg_t || !wu_t || !wd_t || !dy || !dx || !dwg || !dwu || !dwd || !dgate_w)
        return -1;
    if (t < 0 || h <= 0 || f <= 0 || e <= 0 || topk <= 0 || topk > e) return -1;
    const int64_t slots = t * topk;
    for (int64_t s = 0; s < slots; s++)
        if (expert_idx[s] < 0 || expert_idx[s] >= e) return -1;

    const int nt = clamp_threads(threads);
    moe_bctx c;
    memset(&c, 0, sizeof c);
    c.t = t; c.h = h; c.f = f; c.e = e; c.topk = topk; c.slots = slots;
    c.nft = ceil_div_i64(f, MOE_TILE);
    c.nht = ceil_div_i64(h, MOE_TILE);
    c.gt_stride = ceil_div_i64(h, 16) * 16 * f;
    c.dt_stride = ceil_div_i64(f, 16) * 16 * h;
    c.x = x; c.gate_w = gate_w; c.slot2pos = slot2pos;
    c.g = g; c.u = u; c.yb = yb; c.dy = dy;
    c.wg_t = wg_t; c.wu_t = wu_t; c.wd_t = wd_t;
    c.dx = dx; c.dgate_w = dgate_w;
    const int64_t max_blocks = e + slots / MOE_MBLK + 1;

    carver cv = {NULL, 0};
    void *buf = NULL;
    int owned = 0;
    int32_t *cnt = NULL, *off = NULL, *fill = NULL, *active_e = NULL;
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
        active_e = carve(&cv, (size_t)e * 4);
        c.pos2slot = carve(&cv, (size_t)slots * 4);
        c.blocks = carve(&cv, (size_t)max_blocks * sizeof(moe_block));
        c.xg = carve(&cv, (size_t)(slots * h) * 4);
        c.dyb = carve(&cv, (size_t)(slots * h) * 4);
        c.dxs = carve(&cv, (size_t)(slots * h) * 4);
        c.dg = carve(&cv, (size_t)(slots * f) * 4);
        c.du = carve(&cv, (size_t)(slots * f) * 4);
        c.hid = carve(&cv, (size_t)(slots * f) * 4);
    }
    c.off = off;

    /* The saved order must be the stable sort of expert_idx. */
    memset(cnt, 0, (size_t)e * 4);
    for (int64_t s = 0; s < slots; s++) cnt[expert_idx[s]]++;
    off[0] = 0;
    for (int64_t i = 0; i < e; i++) off[i + 1] = off[i] + cnt[i];
    for (int64_t i = 0; i < e; i++) fill[i] = off[i];
    int bad = 0;
    for (int64_t s = 0; s < slots && !bad; s++) {
        const int32_t ex = expert_idx[s];
        const int32_t expected = fill[ex]++;
        if (slot2pos[s] != expected) {
            bad = 1;
        } else {
            c.pos2slot[expected] = (int32_t)s;
        }
    }
    if (bad) {
        little_scratch_put(buf, owned);
        return -1;
    }
    int64_t n_active = 0;
    for (int64_t i = 0; i < e; i++) {
        if (off[i] < off[i + 1]) {
            active_e[n_active++] = (int32_t)i;
            for (int64_t m0 = off[i]; m0 < off[i + 1]; m0 += MOE_MBLK) {
                c.blocks[c.nblk].e = i;
                c.blocks[c.nblk].m0 = m0;
                c.blocks[c.nblk].m1 = min_i64(off[i + 1], m0 + MOE_MBLK);
                c.nblk++;
            }
        } else {
            memset(dwg + i * f * h, 0, (size_t)(f * h) * sizeof(float));
            memset(dwu + i * f * h, 0, (size_t)(f * h) * sizeof(float));
            memset(dwd + i * h * f, 0, (size_t)(h * f) * sizeof(float));
        }
    }
    c.active_e = active_e;
    c.dybv = (act_view){c.dyb, NULL, NULL, NULL, h, NULL};
    c.dgv = (act_view){c.dg, NULL, NULL, NULL, f, NULL};
    c.duv = (act_view){c.du, NULL, NULL, NULL, f, NULL};
    const int64_t n_hid = c.nblk * c.nft;
    const int64_t n_in = c.nblk * c.nht;
    const int64_t n_wgu = n_active * ceil_div_i64(f, MOE_MR) * c.nht;
    const int64_t n_wd = n_active * ceil_div_i64(h, MOE_MR) * c.nft;

    if (nt == 1) {
        for (int64_t p = 0; p < slots; p++) moe_bwd_gather(&c, p);
        for (int64_t it = 0; it < n_hid; it++) moe_bwd_hidden(&c, it);
        for (int64_t it = 0; it < n_in; it++) moe_bwd_input(&c, it);
        for (int64_t ti = 0; ti < t; ti++) moe_bwd_combine(&c, ti);
        for (int64_t it = 0; it < n_wgu; it++) {
            moe_bwd_weight(&c, c.dg, f, c.xg, h, f, h, dwg, it);
            moe_bwd_weight(&c, c.du, f, c.xg, h, f, h, dwu, it);
        }
        for (int64_t it = 0; it < n_wd; it++)
            moe_bwd_weight(&c, c.dyb, h, c.hid, f, h, f, dwd, it);
    } else {
#pragma omp parallel num_threads(nt)
        {
#pragma omp for schedule(static)
            for (int64_t p = 0; p < slots; p++) moe_bwd_gather(&c, p);
#pragma omp for schedule(dynamic, 1)
            for (int64_t it = 0; it < n_hid; it++) moe_bwd_hidden(&c, it);
#pragma omp for schedule(dynamic, 1)
            for (int64_t it = 0; it < n_in; it++) moe_bwd_input(&c, it);
#pragma omp for schedule(static)
            for (int64_t ti = 0; ti < t; ti++) moe_bwd_combine(&c, ti);
#pragma omp for schedule(dynamic, 4)
            for (int64_t it = 0; it < n_wgu; it++) {
                moe_bwd_weight(&c, c.dg, f, c.xg, h, f, h, dwg, it);
                moe_bwd_weight(&c, c.du, f, c.xg, h, f, h, dwu, it);
            }
#pragma omp for schedule(dynamic, 4)
            for (int64_t it = 0; it < n_wd; it++)
                moe_bwd_weight(&c, c.dyb, h, c.hid, f, h, f, dwd, it);
        }
    }
    little_scratch_put(buf, owned);
    return 0;
}
