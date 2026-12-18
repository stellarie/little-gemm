<div align="center">

# ♡ little-gemm ♡

**為小型語言模型打造的小巧又快速的 CPU 矩陣核心~**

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

little-gemm 是一個矩陣核心 C 函式庫，附帶一個小小的 Python 封裝。

- **核心。** f32、q8 與 t2 權重格式，一個分組混合專家核心，以及 OpenMP 執行緒。
- **封裝。** `little_gemm` 套件透過 ctypes 載入函式庫，並接收 numpy 陣列。

權重只需封裝一次。之後每次呼叫都會以 numpy 陣列回傳 `Y`。

| 格式 | 權重 | 縮放 |
|---|---|---|
| `f32` | 封裝的 float32 面板 | 無 |
| `q8` | int8 | 每 32 個值一個 fp16 縮放 |
| `t2` | 三值，每個 2 位元 | 每 128 個值一個 fp16 縮放 |

## 環境需求

- 具備 AVX2、FMA 與 F16C 的 x86-64 Linux 或 Windows。
- CMake，以及支援 OpenMP 5.1 的 GCC 12 或更新版本。Windows 上使用帶 UCRT 的 MinGW-w64 GCC，外加 Ninja。
- `uv`，Python 3.12。

## 安裝 (｀ω´)ゞ

### 1. 建置函式庫

```bash
cmake -S . -B build && cmake --build build -j
```

你會看到 `[100%] Built target little_gemm`。函式庫檔案是 `build/liblittle_gemm.so`。

### 2. 執行測試

```bash
uv run pytest tests -q
```

你會看到 `272 passed, 2 skipped`。

### 在 Windows 上建置

只在建置時把 MinGW-w64 的 `bin` 目錄放進 `PATH`。

```bash
cmake -S . -B build -G Ninja && cmake --build build
uv run pytest tests -q
```

函式庫檔案是 `build/little_gemm.dll`。建置以靜態方式連結執行階段，所以這個 DLL 只相依於 Windows 系統 DLL。
`PATH` 裡沒有 MinGW 的 `bin` 目錄時，Python 也能載入它。

## API

| 函式 | 作用 |
|---|---|
| `f32_pack(w)` | 把 float32 權重 `[N, K]` 封裝成面板 |
| `f32_gemm(x, packed, n, threads)` | 用封裝的權重計算 `x · wᵀ` |
| `q8_quantize(w)` | 回傳 int8 編碼與 fp16 縮放 |
| `q8_gemm(x, wq, ws, k, threads, deq)` | q8 矩陣乘；`deq=True` 先反量化，再走 f32 |
| `t2_quantize(w)`, `t2_pack(tern)` | 三值編碼，然後做 2 位元封裝 |
| `t2_gemm(x, packed, ws, k, threads, deq)` | t2 矩陣乘 |
| `moe_pack(...)`, `moe_grouped(...)` | 混合專家的分組專家 FFN |

一次完整往返。在儲存庫根目錄以 `PYTHONPATH=python` 執行：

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

載入函式庫之前，套件會讀取 `/proc/cpuinfo` 的 `flags` 行。缺少旗標時，它會拋出 `ImportError` 並列出每個缺少的旗標。
在 Windows 上，它透過 `IsProcessorFeaturePresent` 查詢 AVX2，缺少 AVX2 時會拋出 `ImportError`。

## 設定

| 設定 | 位置 | 預設值 |
|---|---|---|
| `LITTLE_GEMM_LIB` | 環境變數 | `build/liblittle_gemm.so`，Windows 上是 `build/little_gemm.dll` |
| `threads` | 每次呼叫 | `1` |

## 開發

重新執行效能測試。torch 與 OpenBLAS 兩列需要 `bench` 群組：

```bash
uv run --group bench python bench/shapes.py --only littlest
uv run --group bench python bench/square.py
```

用 `python docs/charts.py docs` 重新產生圖表，然後對每個 SVG 執行 `rsvg-convert -z 2`。

## 授權

目前還沒有授權檔案。Made with ♡
