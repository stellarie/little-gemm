<div align="center">

# ♡ little-gemm ♡

**Small, fast CPU matrix kernels for small language models~**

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

little-gemm is a C library of matrix kernels with a small Python wrapper.

- **Kernels.** f32, q8, and t2 weight formats, a grouped mixture-of-experts kernel, and OpenMP threads.
- **Wrapper.** The `little_gemm` package loads the library through ctypes and takes numpy arrays.

You pack a weight once. Then each call returns `Y` as a numpy array.

| Format | Weights | Scale |
|---|---|---|
| `f32` | packed float32 panels | none |
| `q8` | int8 | one fp16 scale per 32 values |
| `t2` | ternary, 2 bits each | one fp16 scale per 128 values |

## Requirements

- Linux or Windows on x86-64 with AVX2, FMA, and F16C.
- CMake and GCC 12 or newer with OpenMP 5.1. On Windows, use MinGW-w64 GCC with UCRT, plus Ninja.
- `uv`, Python 3.12.

## Install (｀ω´)ゞ

### 1. Build the library

```bash
cmake -S . -B build && cmake --build build -j
```

You see `[100%] Built target little_gemm`. The library is `build/liblittle_gemm.so`.

### 2. Run the tests

```bash
uv run pytest tests -q
```

You see `272 passed, 2 skipped`.

### Build on Windows

Put the MinGW-w64 `bin` directory on `PATH` for the build only.

```bash
cmake -S . -B build -G Ninja && cmake --build build
uv run pytest tests -q
```

The library is `build/little_gemm.dll`. The build links the runtime statically, so the DLL needs only Windows system DLLs.
Python loads it without the MinGW `bin` directory on `PATH`.

## API

| Function | What it does |
|---|---|
| `f32_pack(w)` | Packs a float32 weight `[N, K]` into panels |
| `f32_gemm(x, packed, n, threads)` | Computes `x · wᵀ` with a packed weight |
| `q8_quantize(w)` | Returns int8 codes and fp16 scales |
| `q8_gemm(x, wq, ws, k, threads, deq)` | q8 matmul; `deq=True` dequantizes, then runs f32 |
| `t2_quantize(w)`, `t2_pack(tern)` | Ternary codes, then the 2-bit packing |
| `t2_gemm(x, packed, ws, k, threads, deq)` | t2 matmul |
| `moe_pack(...)`, `moe_grouped(...)` | Grouped expert FFN for mixture-of-experts |

One round trip. Run it from the repository root with `PYTHONPATH=python`:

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

Before it loads the library, the package reads the `flags` line of `/proc/cpuinfo`. It raises `ImportError` and names each missing flag.
On Windows it asks `IsProcessorFeaturePresent` for AVX2 and raises `ImportError` when AVX2 is absent.

## Configuration

| Setting | Where | Default |
|---|---|---|
| `LITTLE_GEMM_LIB` | environment | `build/liblittle_gemm.so`, or `build/little_gemm.dll` on Windows |
| `threads` | each call | `1` |

## Develop

Run the benchmarks again. The torch and OpenBLAS rows need the `bench` group:

```bash
uv run --group bench python bench/shapes.py --only littlest
uv run --group bench python bench/square.py
```

Draw the charts again with `python docs/charts.py docs`, then `rsvg-convert -z 2` on each SVG.

## License

No license file yet. Made with ♡
