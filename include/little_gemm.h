/*
 * little_gemm: CPU matrix kernels for little-infer (AVX2 + FMA, OpenMP).
 *
 * Convention for every kernel:  Y[M,N] = X[M,K] * W[N,K]^T
 *   - X is fp32, row-major.
 *   - W is a weight matrix of N output rows and K input columns.
 *   - Y is fp32, row-major.
 *   - `threads` is explicit. 1 runs without any OpenMP region.
 *
 * Return codes: 0 on success, negative on error (-1 bad argument, -2 no memory).
 *
 * Thread safety: one caller thread at a time per process shares one scratch
 * arena. A second concurrent caller falls back to malloc.
 */
#ifndef LITTLE_GEMM_H
#define LITTLE_GEMM_H

#include <stdint.h>

#ifdef LITTLE_GEMM_STATIC
#  define LITTLE_API
#elif defined(_WIN32)
#  ifdef LITTLE_GEMM_BUILD
#    define LITTLE_API __declspec(dllexport)
#  else
#    define LITTLE_API __declspec(dllimport)
#  endif
#else
#  define LITTLE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LITTLE_ABI_VERSION 1

/* Weight formats, used by the grouped MoE entry points. */
#define LITTLE_FMT_F32 0
#define LITTLE_FMT_Q8 1
#define LITTLE_FMT_T2 2

#define LITTLE_Q8_BLOCK 32
#define LITTLE_T2_BLOCK 128
#define LITTLE_ACT_PAD 128

LITTLE_API int little_abi_version(void);
LITTLE_API int little_max_threads(void);

/* ---- f32: panel-packed fp32 GEMM and GEMV ------------------------------ */

/* Packed layout: [ceil(N/16)][K][16] floats. Columns past N are zero. */
LITTLE_API int64_t little_f32_packed_floats(int64_t n, int64_t k);
LITTLE_API void little_f32_pack(const float *w, int64_t n, int64_t k, float *out);
/* Same bytes as little_f32_pack, panels split across threads. */
LITTLE_API void little_f32_pack_mt(const float *w, int64_t n, int64_t k, float *out,
                                   int threads);
/* Packs the transpose of w[k][n] as an N x K matrix, without a transposed copy. */
LITTLE_API void little_f32_pack_t(const float *w, int64_t k, int64_t n, float *out,
                                  int threads);
/* dst[cols][rows] = src[rows][cols]. */
LITTLE_API void little_f32_transpose(const float *src, int64_t rows, int64_t cols,
                                     float *dst, int threads);
LITTLE_API void little_f32_unpack(const float *packed, int64_t n, int64_t k, float *w);
LITTLE_API int little_f32_gemm(const float *x, int64_t m, const float *wp,
                               int64_t n, int64_t k, float *y, int threads);
LITTLE_API int little_f32_gemv(const float *x, const float *wp, int64_t n,
                               int64_t k, float *y, int threads);

/* ---- activation quantization (shared by q8 and t2) --------------------- */

/* kp = K rounded up to 128. xq is [M][kp] int8, xs is [M] fp32 (amax/127),
 * bsum is [M][kp/128] int32 sums of xq per 128 block (may be NULL). */
LITTLE_API int64_t little_act_kp(int64_t k);
LITTLE_API void little_act_quantize(const float *x, int64_t m, int64_t k,
                                    int8_t *xq, float *xs, int32_t *bsum,
                                    int threads);

/* One fp32 scale per 128 block of each row: xs is [M][kp/128] (amax/127).
 * Zero columns past K never count toward amax. */
LITTLE_API void little_act_quantize_blk(const float *x, int64_t m, int64_t k,
                                        int8_t *xq, float *xs, int threads);

/* ---- q8: int8 weights, one fp16 scale per 32 values --------------------- */

/* wq is [N][kp32] int8 in [-127,127]. ws is [N][kp32/32] fp16 bit patterns.
 * kp32 = K rounded up to 32. pow2_scale != 0 rounds each scale up to a power
 * of two (UE8M0 style). */
LITTLE_API int64_t little_q8_kp(int64_t k);
LITTLE_API void little_q8_quantize(const float *w, int64_t n, int64_t k,
                                   int pow2_scale, int8_t *wq, uint16_t *ws);
LITTLE_API int little_q8_gemm(const float *x, int64_t m, const int8_t *wq,
                              const uint16_t *ws, int64_t n, int64_t k,
                              float *y, int threads);
LITTLE_API int little_q8_gemv(const float *x, const int8_t *wq,
                              const uint16_t *ws, int64_t n, int64_t k,
                              float *y, int threads);
/* Same math with activations already quantized by little_act_quantize. */
LITTLE_API int little_q8_gemm_q(const int8_t *xq, const float *xs, int64_t m,
                                const int8_t *wq, const uint16_t *ws,
                                int64_t n, int64_t k, float *y, int threads);
/* Block-scale activations. xs is [M][kp/128] from little_act_quantize_blk.
 * The default row-scale entry points keep their outputs. */
LITTLE_API int little_q8_gemm_qb(const int8_t *xq, const float *xs, int64_t m,
                                 const int8_t *wq, const uint16_t *ws,
                                 int64_t n, int64_t k, float *y, int threads);
LITTLE_API int little_q8_gemm_b(const float *x, int64_t m, const int8_t *wq,
                                const uint16_t *ws, int64_t n, int64_t k,
                                float *y, int threads);
/* Dequantize weights to fp32 and run the f32 GEMM. For large M. */
LITTLE_API int little_q8_gemm_deq(const float *x, int64_t m, const int8_t *wq,
                                  const uint16_t *ws, int64_t n, int64_t k,
                                  float *y, int threads);

/* ---- t2: ternary weights, 2 bits per value, one fp16 scale per 128 ------ */

/* Packed: [N][kp128/4] bytes. Code = weight + 1 (0,1,2). In each 128 block
 * byte j holds the codes of values j, j+32, j+64, j+96 at bit offsets
 * 0, 2, 4, 6. ws is [N][kp128/128] fp16 bit patterns. */
LITTLE_API int64_t little_t2_kp(int64_t k);
/* Absmean ternary quantizer. tern is [N][K] int8 in {-1,0,1}.
 * pack pads K to kp128 with the value 0. unpack drops the padding. */
LITTLE_API void little_t2_quantize(const float *w, int64_t n, int64_t k,
                                   int8_t *tern, uint16_t *ws);
LITTLE_API void little_t2_pack(const int8_t *tern, int64_t n, int64_t k,
                               uint8_t *packed);
LITTLE_API void little_t2_unpack(const uint8_t *packed, int64_t n, int64_t k,
                                 int8_t *tern);
LITTLE_API int little_t2_gemm(const float *x, int64_t m, const uint8_t *wp,
                              const uint16_t *ws, int64_t n, int64_t k,
                              float *y, int threads);
LITTLE_API int little_t2_gemv(const float *x, const uint8_t *wp,
                              const uint16_t *ws, int64_t n, int64_t k,
                              float *y, int threads);
LITTLE_API int little_t2_gemm_q(const int8_t *xq, const float *xs,
                                const int32_t *bsum, int64_t m,
                                const uint8_t *wp, const uint16_t *ws,
                                int64_t n, int64_t k, float *y, int threads);
LITTLE_API int little_t2_gemm_deq(const float *x, int64_t m, const uint8_t *wp,
                                  const uint16_t *ws, int64_t n, int64_t k,
                                  float *y, int threads);

/* ---- moe_grouped -------------------------------------------------------- */

/* Bytes of one matrix [n][k] in a format, and bytes of its scale array. */
LITTLE_API int64_t little_matrix_bytes(int fmt, int64_t n, int64_t k);
LITTLE_API int64_t little_scale_bytes(int fmt, int64_t n, int64_t k);

/*
 * Gated expert FFN with routing:
 *   y[t] = sum_j gate_w[t][j] * Down_e( silu(Gate_e x[t]) * (Up_e x[t]) ),
 *   e = expert_idx[t][j].
 * Gate and Up are [F][H]. Down is [H][F]. Each is stacked over E experts in
 * one array, expert stride = little_matrix_bytes / little_scale_bytes.
 * Tokens are sorted by expert and each active expert runs one segmented GEMM.
 * Experts with no tokens are not read. gate_w may be NULL (all 1.0).
 * With e = 1, topk = 1 this is a dense gated FFN (shared expert).
 */
LITTLE_API int little_moe_grouped(
    int fmt, const float *x, int64_t t, int64_t h, int64_t f, int64_t e,
    int64_t topk, const int32_t *expert_idx, const float *gate_w,
    const void *wg, const uint16_t *wg_s, const void *wu, const uint16_t *wu_s,
    const void *wd, const uint16_t *wd_s, float *y, int threads);

/*
 * Training forward for f32 experts: little_moe_grouped plus the state the
 * backward needs, written to caller buffers in expert order.
 *   g, u:     [t * topk][f]   gate and up before SwiGLU.
 *   yb:       [t * topk][h]   expert output before the gate weight.
 *   slot2pos: [t * topk]      row of slot s in expert order (stable sort).
 * wg, wu, wd are little_f32_pack panels of Gate [F][H], Up [F][H], Down [H][F]
 * per expert. y is the same bits as little_moe_grouped returns.
 */
LITTLE_API int little_moe_grouped_save(
    const float *x, int64_t t, int64_t h, int64_t f, int64_t e, int64_t topk,
    const int32_t *expert_idx, const float *gate_w, const float *wg,
    const float *wu, const float *wd, float *y, float *g, float *u, float *yb,
    int32_t *slot2pos, int threads);

/*
 * Backward of little_moe_grouped_save, given dy [t][h] of y.
 *   wg_t, wu_t: per expert, little_f32_pack_t panels of Gate^T and Up^T
 *               (N = h, K = f). wd_t: panels of Down^T (N = f, K = h).
 *   dx [t][h], dgate_w [t][topk], dwg and dwu [e][f][h], dwd [e][h][f].
 * An expert with no tokens gets zero weight gradients. Each output has one
 * fixed sum order, so the bits do not depend on `threads`.
 * Returns -1 when slot2pos is not the stable sort of expert_idx.
 */
LITTLE_API int little_moe_grouped_bwd(
    const float *x, int64_t t, int64_t h, int64_t f, int64_t e, int64_t topk,
    const int32_t *expert_idx, const float *gate_w, const int32_t *slot2pos,
    const float *g, const float *u, const float *yb, const float *wg_t,
    const float *wu_t, const float *wd_t, const float *dy, float *dx,
    float *dwg, float *dwu, float *dwd, float *dgate_w, int threads);

/* ---- probes: peak rates for the roofline -------------------------------- */

/* Each returns the aggregate rate over `threads` threads. */
LITTLE_API double little_probe_fma_gflops(int threads, int64_t iters);
LITTLE_API double little_probe_i8dot_gops(int threads, int64_t iters);
/* Read bandwidth in GB/s. total_bytes is split over threads. */
LITTLE_API double little_probe_read_gbs(int threads, int64_t total_bytes,
                                        int64_t passes);
/* Mean seconds of one empty parallel region. */
LITTLE_API double little_probe_fork_join_s(int threads, int64_t reps);
LITTLE_API void little_noop(int64_t a, int64_t b, int64_t c, int64_t d,
                            int64_t e, int64_t f, int64_t g);

#ifdef __cplusplus
}
#endif

#endif
