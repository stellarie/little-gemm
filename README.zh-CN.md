<div align="center">

# ♡ little-gemm ♡

**为小语言模型打造的小巧又快速的原生 C11 CPU 矩阵内核~**

[English](README.md) · 简体中文 · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`little-gemm` (๑˃ᴗ˂)ﻭ

</div>

> 这是一个概念验证。目标平台是带 AVX2、FMA 和 F16C 的 x86-64。目前只在一颗 Zen 3 CPU 上测试过。

## 先看基准测试 ♡

little-gemm 计算 `Y = X·Wᵀ`。在小模型的形状上，它与 OpenBLAS 一样快，并且比 torch 快。

<p align="center"><img src="docs/bench-littlest.zh-CN.png" alt="条形图：在 littlest 模型形状上，little-gemm 的速度相对 OpenBLAS 的百分比。训练形状为 97 到 106，提示为 161，解码为 127 到 156；torch 为 63 到 98。" width="860"></p>

<p align="center"><img src="docs/bench-square.zh-CN.png" alt="条形图：8 线程方阵乘法的 GFLOP/s。little-gemm 在 256 和 1024 领先；OpenBLAS 在 2048 和 4096 领先。" width="860"></p>

| 结果 | 数值 |
|---|---|
| 训练形状，M=2048 | OpenBLAS 的 96% 到 117%，torch 的 118% 到 187% |
| 训练形状占实测 FMA 峰值的比例 | 77% 到 93% |
| 解码，M=1 | OpenBLAS 的 127% 到 287% |
| 方阵 256 到 1024 | OpenBLAS 的 97% 到 112% |
| 方阵 2048 和 4096，8 线程 | OpenBLAS 的 86% 到 89% |
| q8 解码对比 f32 解码 | 快 2.34 倍（各形状中位数） |
| t2 解码对比 f32 解码 | 快 4.06 倍（各形状中位数） |

机器：Ryzen 7 5700G（Zen 3，8 核），DDR4 双通道，performance 调速器。OpenBLAS 0.3.34 来自 numpy，torch 2.14.1 走 CPU 路径。每格重复 5 次，报告中位数。

> 请读一下局限 (´ ˘ `)
> - 8 线程的大方阵上 OpenBLAS 领先。可能的原因是缺少 N 方向的缓存分块。目前还没有性能剖析来确认。
> - 这颗 CPU 没有 VNNI。所以 int8 在这里没有比 fp32 更强的算力。q8 和 t2 的收益来自更少的权重字节。
> - OpenBLAS 在 Zen 3 上使用它的 Haswell 内核。没有测试 BLIS 和 MKL。

## 这是什么？

little-gemm 是一个零 Python 依赖的原生 C11 AVX2 矩阵内核库。

- **内核。** f32、q8 和 t2 权重格式，一个分组混合专家内核，以及 OpenMP 线程。
- **构建产物。** 用于 C ABI / FFI 的动态库（`liblittle_gemm.so` 或 `little_gemm.dll`），以及用于零 DLL 原生 C / Rust 链接的静态库（`liblittle_gemm_static.a`，配合 `LITTLE_GEMM_STATIC`）。

权重只需打包或量化一次。之后每次调用都会把 `Y` 写入你的输出缓冲区。

| 格式 | 权重 | 缩放 |
|---|---|---|
| `f32` | 打包的 float32 面板 | 无 |
| `q8` | int8 | 每 32 个值一个 fp16 缩放 |
| `t2` | 三值，每个 2 位 | 每 128 个值一个 fp16 缩放 |

## 环境要求

- 带 AVX2、FMA 和 F16C 的 x86-64 Linux 或 Windows。
- CMake 3.20 或更新版本、Ninja，以及支持 OpenMP 5.1 的 GCC 12 或更新版本。
- Windows 上使用带 UCRT 的 MinGW-w64 GCC（只需在构建时把它的 `bin` 目录放进 `PATH`）。

## 安装 (｀ω´)ゞ

### 1. 构建库

```bash
cmake -S . -B build -G Ninja && cmake --build build
```

构建会生成 `build/liblittle_gemm.so`（Windows 上是 `build/little_gemm.dll`）以及 `build/liblittle_gemm_static.a`。在 Windows 上，DLL 以静态方式链接运行时，只依赖 Windows 系统 DLL。

### 2. 运行测试

```bash
ctest --test-dir build --output-on-failure
```

你会看到 `100% tests passed out of 1`。`tests/test_little_gemm.c` 中的原生 C 测试套件会运行 22 项检查，覆盖 f32、q8、t2、MoE、边界条件与多线程一致性。

## API

包含 `include/little_gemm.h`。链接 `liblittle_gemm_static.a` 时定义 `LITTLE_GEMM_STATIC`。

| 函数 | 作用 |
|---|---|
| `little_f32_packed_floats`、`little_f32_pack`、`little_f32_pack_mt` | 计算大小并把 float32 权重 `[N, K]` 打包成面板 |
| `little_f32_gemm`、`little_f32_gemv` | 用打包的 float32 权重计算 `X · Wᵀ` |
| `little_q8_quantize` | 把 float32 权重量化为 int8 编码和 fp16 缩放 |
| `little_q8_gemm`、`little_q8_gemm_deq` | q8 矩阵乘；`_deq` 先反量化，再走 f32 |
| `little_t2_quantize`、`little_t2_pack` | 三值编码，然后做 2 位打包 |
| `little_t2_gemm`、`little_t2_gemm_deq` | t2 矩阵乘；`_deq` 先反量化，再走 f32 |
| `little_moe_grouped`、`little_moe_grouped_save`、`little_moe_grouped_bwd` | 混合专家的分组专家 FFN 前向与反向 |

一次 C 语言完整往返：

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

## 配置

| 设置 | 位置 | 默认值 |
|---|---|---|
| `LITTLE_GEMM_BUILD_TESTS` | CMake 选项 | `ON` |
| `LITTLE_GEMM_BUILD_BENCH` | CMake 选项 | `ON` |
| `LITTLE_GEMM_STATIC` | 编译宏定义 | 由 `little_gemm_static` 设置 |
| `threads` | 每次调用 | 由调用方传入（`1` 会跳过 OpenMP） |

## 开发

运行原生 C 基准测试套件（`bench/bench_little_gemm.c`）：

```bash
./build/little_gemm_bench
```

在 Windows 上运行 `.\build\little_gemm_bench.exe`。

## 许可证

暂时还没有许可证文件。Made with ♡
