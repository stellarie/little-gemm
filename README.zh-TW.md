<div align="center">

# ♡ little-gemm ♡

**為小型語言模型打造的小巧又快速的原生 C11 CPU 矩陣核心~**

[English](README.md) · [简体中文](README.zh-CN.md) · 繁體中文 · [日本語](README.ja.md)

`little-gemm` (๑˃ᴗ˂)ﻭ

</div>

> 這是一個概念驗證。目標平台是具備 AVX2、FMA 與 F16C 的 x86-64。目前只在一顆 Zen 3 CPU 上測試過。

## 先看效能測試 ♡

little-gemm 計算 `Y = X·Wᵀ`。在小模型的形狀上，它和 OpenBLAS 一樣快，而且比 torch 快。

<p align="center"><img src="docs/bench-littlest.zh-TW.png" alt="長條圖：在 littlest 模型形狀上，little-gemm 的速度相對 OpenBLAS 的百分比。訓練形狀為 97 到 106，提示為 161，解碼為 127 到 156；torch 為 63 到 98。" width="860"></p>

<p align="center"><img src="docs/bench-square.zh-TW.png" alt="長條圖：8 執行緒方陣乘法的 GFLOP/s。little-gemm 在 256 與 1024 領先；OpenBLAS 在 2048 與 4096 領先。" width="860"></p>

| 結果 | 數值 |
|---|---|
| 訓練形狀，M=2048 | OpenBLAS 的 96% 到 117%，torch 的 118% 到 187% |
| 訓練形狀佔實測 FMA 峰值的比例 | 77% 到 93% |
| 解碼，M=1 | OpenBLAS 的 127% 到 287% |
| 方陣 256 到 1024 | OpenBLAS 的 97% 到 112% |
| 方陣 2048 與 4096，8 執行緒 | OpenBLAS 的 86% 到 89% |
| q8 解碼對比 f32 解碼 | 快 2.34 倍（各形狀中位數） |
| t2 解碼對比 f32 解碼 | 快 4.06 倍（各形狀中位數） |

機器：Ryzen 7 5700G（Zen 3，8 核心），DDR4 雙通道，performance 調速器。OpenBLAS 0.3.34 來自 numpy，torch 2.14.1 走 CPU 路徑。每格重複 5 次，回報中位數。

> 請讀一下限制 (´ ˘ `)
> - 8 執行緒的大方陣上 OpenBLAS 領先。可能的原因是缺少 N 方向的快取分塊。目前還沒有效能剖析來確認。
> - 這顆 CPU 沒有 VNNI。所以 int8 在這裡沒有比 fp32 更強的算力。q8 與 t2 的收益來自更少的權重位元組。
> - OpenBLAS 在 Zen 3 上使用它的 Haswell 核心。沒有測試 BLIS 與 MKL。

## 這是什麼？

little-gemm 是一個零 Python 相依的原生 C11 AVX2 矩陣核心函式庫。

- **核心。** f32、q8 與 t2 權重格式，一個分組混合專家核心，以及 OpenMP 執行緒。
- **建置產物。** 用於 C ABI / FFI 的動態函式庫（`liblittle_gemm.so` 或 `little_gemm.dll`），以及用於零 DLL 原生 C / Rust 連結的靜態函式庫（`liblittle_gemm_static.a`，搭配 `LITTLE_GEMM_STATIC`）。

權重只需封裝或量化一次。之後每次呼叫都會把 `Y` 寫入你的輸出緩衝區。

| 格式 | 權重 | 縮放 |
|---|---|---|
| `f32` | 封裝的 float32 面板 | 無 |
| `q8` | int8 | 每 32 個值一個 fp16 縮放 |
| `t2` | 三值，每個 2 位元 | 每 128 個值一個 fp16 縮放 |

## 環境需求

- 具備 AVX2、FMA 與 F16C 的 x86-64 Linux 或 Windows。
- CMake 3.20 或更新版本、Ninja，以及支援 OpenMP 5.1 的 GCC 12 或更新版本。
- Windows 上使用帶 UCRT 的 MinGW-w64 GCC（只需在建置時把它的 `bin` 目錄放進 `PATH`）。

## 安裝 (｀ω´)ゞ

### 1. 建置函式庫

```bash
cmake -S . -B build -G Ninja && cmake --build build
```

建置會產生 `build/liblittle_gemm.so`（Windows 上是 `build/little_gemm.dll`）以及 `build/liblittle_gemm_static.a`。在 Windows 上，DLL 以靜態方式連結執行階段，只相依於 Windows 系統 DLL。

### 2. 執行測試

```bash
ctest --test-dir build --output-on-failure
```

你會看到 `100% tests passed out of 1`。`tests/test_little_gemm.c` 中的原生 C 測試套件會執行 22 項檢查，涵蓋 f32、q8、t2、MoE、邊界條件與多執行緒一致性。

## API

引入 `include/little_gemm.h`。連結 `liblittle_gemm_static.a` 時請定義 `LITTLE_GEMM_STATIC`。

| 函式 | 作用 |
|---|---|
| `little_f32_packed_floats`、`little_f32_pack`、`little_f32_pack_mt` | 計算大小並把 float32 權重 `[N, K]` 封裝成面板 |
| `little_f32_gemm`、`little_f32_gemv` | 用封裝的 float32 權重計算 `X · Wᵀ` |
| `little_q8_quantize` | 把 float32 權重量化為 int8 編碼與 fp16 縮放 |
| `little_q8_gemm`、`little_q8_gemm_deq` | q8 矩陣乘；`_deq` 先反量化，再走 f32 |
| `little_t2_quantize`、`little_t2_pack` | 三值編碼，然後做 2 位元封裝 |
| `little_t2_gemm`、`little_t2_gemm_deq` | t2 矩陣乘；`_deq` 先反量化，再走 f32 |
| `little_moe_grouped`、`little_moe_grouped_save`、`little_moe_grouped_bwd` | 混合專家的分組專家 FFN 前向與反向 |

一次 C 語言完整往返：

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

## 設定

| 設定 | 位置 | 預設值 |
|---|---|---|
| `LITTLE_GEMM_BUILD_TESTS` | CMake 選項 | `ON` |
| `LITTLE_GEMM_BUILD_BENCH` | CMake 選項 | `ON` |
| `LITTLE_GEMM_STATIC` | 編譯巨集定義 | 由 `little_gemm_static` 設定 |
| `threads` | 每次呼叫 | 由呼叫端傳入（`1` 會略過 OpenMP） |

## 開發

執行原生 C 效能測試套件（`bench/bench_little_gemm.c`）：

```bash
./build/little_gemm_bench
```

在 Windows 上執行 `.\build\little_gemm_bench.exe`。

## 授權

目前還沒有授權檔案。Made with ♡
