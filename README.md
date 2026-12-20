<div align="center">

# ♡ little-gemm ♡

**Small, fast native C11 CPU matrix kernels for small language models~**

English · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`little-gemm` (๑˃ᴗ˂)ﻭ

</div>

> A proof of concept. It targets x86-64 with AVX2, FMA, and F16C. It is tested on one Zen 3 CPU only.

## Benchmarks first ♡

little-gemm computes `Y = X·Wᵀ`. On the shapes of a small model, it runs at the speed of OpenBLAS and faster than torch.

<p align="center"><img src="docs/bench-littlest.png" alt="Bar chart: little-gemm speed as a percent of OpenBLAS on littlest model shapes. Training shapes are 97 to 106, prompt is 161, decode is 127 to 156; torch is 63 to 98." width="860"></p>

<p align="center"><img src="docs/bench-square.png" alt="Bar chart of square matmul GFLOP/s at 8 threads. little-gemm leads at 256 and 1024; OpenBLAS leads at 2048 and 4096." width="860"></p>

| Result | Value |
|---|---|
| Training shapes, M=2048 | 96 to 117 percent of OpenBLAS, 118 to 187 percent of torch |
| Share of measured FMA peak, training shapes | 77 to 93 percent |
| Decode, M=1 | 127 to 287 percent of OpenBLAS |
| Square 256 to 1024 | 97 to 112 percent of OpenBLAS |
| Square 2048 and 4096, 8 threads | 86 to 89 percent of OpenBLAS |
| q8 decode against f32 decode | 2.34 times faster (median over shapes) |
| t2 decode against f32 decode | 4.06 times faster (median over shapes) |

Machine: Ryzen 7 5700G (Zen 3, 8 cores), DDR4 dual channel, performance governor. OpenBLAS 0.3.34 from numpy, torch 2.14.1 CPU path. Five repeats per cell, median reported.

> Read the limits (´ ˘ `)
> - OpenBLAS leads on large squares at 8 threads. The probable cause is the missing N-direction cache block. No profile confirms it yet.
> - This CPU has no VNNI. So int8 gives no compute gain over fp32 here. The q8 and t2 gains come from fewer weight bytes.
> - OpenBLAS uses its Haswell kernel on Zen 3. BLIS and MKL were not tested.

## What is this?

little-gemm is a zero-Python, native C11 library of AVX2 matrix kernels.

- **Kernels.** f32, q8, and t2 weight formats, a grouped mixture-of-experts kernel, and OpenMP threads.
- **Targets.** A shared library (`liblittle_gemm.so` or `little_gemm.dll`) for C ABI / FFI, and a static library (`liblittle_gemm_static.a` with `LITTLE_GEMM_STATIC`) for zero-DLL C and Rust linking.

You pack or quantize a weight once. Then each call writes `Y` into your output buffer.

| Format | Weights | Scale |
|---|---|---|
| `f32` | packed float32 panels | none |
| `q8` | int8 | one fp16 scale per 32 values |
| `t2` | ternary, 2 bits each | one fp16 scale per 128 values |

## Requirements

- Linux or Windows on x86-64 with AVX2, FMA, and F16C.
- CMake 3.20 or newer, Ninja, and GCC 12 or newer with OpenMP 5.1.
- On Windows, use MinGW-w64 GCC with UCRT (put its `bin` directory on `PATH` for the build only).

## Install (｀ω´)ゞ

### 1. Build the libraries

```bash
cmake -S . -B build -G Ninja && cmake --build build
```

You get `build/liblittle_gemm.so` (or `build/little_gemm.dll` on Windows) and `build/liblittle_gemm_static.a`. On Windows, the DLL links the runtime statically and needs only Windows system DLLs.

### 2. Run the tests

```bash
ctest --test-dir build --output-on-failure
```

You see `100% tests passed out of 1`. The native C suite in `tests/test_little_gemm.c` runs 22 checks across f32, q8, t2, MoE, edge cases, and thread consistency.

## API

Include `include/little_gemm.h`. Define `LITTLE_GEMM_STATIC` when linking against `liblittle_gemm_static.a`.

| Function | What it does |
|---|---|
| `little_f32_packed_floats`, `little_f32_pack`, `little_f32_pack_mt` | Sizes and packs a float32 weight `[N, K]` into panels |
| `little_f32_gemm`, `little_f32_gemv` | Computes `X · Wᵀ` with packed float32 weights |
| `little_q8_quantize` | Quantizes float32 weights into int8 codes and fp16 scales |
| `little_q8_gemm`, `little_q8_gemm_deq` | q8 matmul; `_deq` dequantizes, then runs f32 |
| `little_t2_quantize`, `little_t2_pack` | Ternary codes, then 2-bit packing |
| `little_t2_gemm`, `little_t2_gemm_deq` | t2 matmul; `_deq` dequantizes, then runs f32 |
| `little_moe_grouped`, `little_moe_grouped_save`, `little_moe_grouped_bwd` | Grouped expert FFN forward and backward for mixture-of-experts |

One C round trip:

```c
#include <stdlib.h>
#include "little_gemm.h"

int run_example(const float *x, const float *w, float *y,
                int64_t m, int64_t n, int64_t k) {
    int64_t nfloats = little_f32_packed_floats(n, k);
    float *wp = (float *)malloc((size_t)nfloats * sizeof(float));
    if (!wp) return -2;

    little_f32_pack_mt(w, n, k, wp, 4);
    int rc = little_f32_gemm(x, m, wp, n, k, y, 4);
    free(wp);
    return rc;
}
```

## Configuration

| Setting | Where | Default |
|---|---|---|
| `LITTLE_GEMM_BUILD_TESTS` | CMake option | `ON` |
| `LITTLE_GEMM_BUILD_BENCH` | CMake option | `ON` |
| `LITTLE_GEMM_STATIC` | compile definition | set by `little_gemm_static` |
| `threads` | each call | caller-supplied (`1` skips OpenMP) |

## Develop

Run the native C benchmark suite (`bench/bench_little_gemm.c`):

```bash
./build/little_gemm_bench
```

On Windows, run `.\build\little_gemm_bench.exe`.

## License

No license file yet. Made with ♡
