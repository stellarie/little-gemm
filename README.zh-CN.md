<div align="center">

# ♡ little-gemm ♡

**为小语言模型打造的小巧又快速的 CPU 矩阵内核~**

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

little-gemm 是一个矩阵内核 C 库，附带一个小小的 Python 封装。

- **内核。** f32、q8 和 t2 权重格式，一个分组混合专家内核，以及 OpenMP 线程。
- **封装。** `little_gemm` 包通过 ctypes 加载库，并接收 numpy 数组。

权重只需打包一次。之后每次调用都会以 numpy 数组返回 `Y`。

| 格式 | 权重 | 缩放 |
|---|---|---|
| `f32` | 打包的 float32 面板 | 无 |
| `q8` | int8 | 每 32 个值一个 fp16 缩放 |
| `t2` | 三值，每个 2 位 | 每 128 个值一个 fp16 缩放 |

## 环境要求

- 带 AVX2、FMA 和 F16C 的 x86-64 Linux 或 Windows。
- CMake，以及支持 OpenMP 5.1 的 GCC 12 或更新版本。Windows 上使用带 UCRT 的 MinGW-w64 GCC，外加 Ninja。
- `uv`，Python 3.12。

## 安装 (｀ω´)ゞ

### 1. 构建库

```bash
cmake -S . -B build && cmake --build build -j
```

你会看到 `[100%] Built target little_gemm`。库文件是 `build/liblittle_gemm.so`。

### 2. 运行测试

```bash
uv run pytest tests -q
```

你会看到 `272 passed, 2 skipped`。

### 在 Windows 上构建

只在构建时把 MinGW-w64 的 `bin` 目录放进 `PATH`。

```bash
cmake -S . -B build -G Ninja && cmake --build build
uv run pytest tests -q
```

库文件是 `build/little_gemm.dll`。构建以静态方式链接运行时，所以这个 DLL 只依赖 Windows 系统 DLL。
`PATH` 里没有 MinGW 的 `bin` 目录时，Python 也能加载它。

## API

| 函数 | 作用 |
|---|---|
| `f32_pack(w)` | 把 float32 权重 `[N, K]` 打包成面板 |
| `f32_gemm(x, packed, n, threads)` | 用打包的权重计算 `x · wᵀ` |
| `q8_quantize(w)` | 返回 int8 编码和 fp16 缩放 |
| `q8_gemm(x, wq, ws, k, threads, deq)` | q8 矩阵乘；`deq=True` 先反量化，再走 f32 |
| `t2_quantize(w)`, `t2_pack(tern)` | 三值编码，然后做 2 位打包 |
| `t2_gemm(x, packed, ws, k, threads, deq)` | t2 矩阵乘 |
| `moe_pack(...)`, `moe_grouped(...)` | 混合专家的分组专家 FFN |

一次完整往返。在仓库根目录用 `PYTHONPATH=python` 运行：

```python
import numpy as np
import little_gemm as lg

rng = np.random.default_rng(0)
x = rng.standard_normal((4, 256), dtype=np.float32)
w = rng.standard_normal((1024, 256), dtype=np.float32)

packed = lg.f32_pack(w)
y = lg.f32_gemm(x, packed, n=1024, threads=8)
print(y.shape, np.abs(y - x @ w.T).max())   # (4, 1024) 0.0

wq, ws = lg.q8_quantize(w)
y8 = lg.q8_gemm(x, wq, ws, k=256)
print(np.abs(y8 - x @ w.T).max() / np.abs(x @ w.T).max())   # 0.00915...
```

加载库之前，包会读取 `/proc/cpuinfo` 的 `flags` 行。缺少标志时，它抛出 `ImportError` 并列出每个缺少的标志。
在 Windows 上，它通过 `IsProcessorFeaturePresent` 查询 AVX2，缺少 AVX2 时抛出 `ImportError`。

## 配置

| 设置 | 位置 | 默认值 |
|---|---|---|
| `LITTLE_GEMM_LIB` | 环境变量 | `build/liblittle_gemm.so`，Windows 上是 `build/little_gemm.dll` |
| `threads` | 每次调用 | `1` |

## 开发

重新运行基准测试。torch 和 OpenBLAS 两行需要 `bench` 组：

```bash
uv run --group bench python bench/shapes.py --only littlest
uv run --group bench python bench/square.py
```

用 `python docs/charts.py docs` 重新生成图表，然后对每个 SVG 运行 `rsvg-convert -z 2`。

## 许可证

暂时还没有许可证文件。Made with ♡
