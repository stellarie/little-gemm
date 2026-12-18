<div align="center">

# ♡ little-gemm ♡

**小規模言語モデル向けの、小さくて高速な CPU 行列カーネル~**

[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · 日本語

`little-gemm` (๑˃ᴗ˂)ﻭ

</div>

> 概念実証です。AVX2、FMA、F16C を備えた x86-64 を対象としています。テストは 1 基の Zen 3 CPU のみで実施しています。

## まずはベンチマーク ♡

little-gemm は `Y = X·Wᵀ` を計算します。小規模モデルの形状では OpenBLAS と同等の速度で動作し、torch より高速です。

<p align="center"><img src="docs/bench-littlest.ja.png" alt="littlest モデル形状における little-gemm の速度を OpenBLAS 比のパーセントで示した棒グラフです。学習形状は 97 から 106、プロンプトは 161、デコードは 127 から 156、torch は 63 から 98 です。" width="860"></p>

<p align="center"><img src="docs/bench-square.ja.png" alt="8 スレッドでの正方行列積の GFLOP/s を示した棒グラフです。256 と 1024 では little-gemm が上回り、2048 と 4096 では OpenBLAS が上回ります。" width="860"></p>

| 結果 | 値 |
|---|---|
| 学習形状（M=2048） | OpenBLAS の 96%〜117%、torch の 118%〜187% |
| 実測 FMA ピークに対する割合（学習形状） | 77%〜93% |
| デコード（M=1） | OpenBLAS の 127%〜287% |
| 正方行列 256〜1024 | OpenBLAS の 97%〜112% |
| 正方行列 2048・4096（8 スレッド） | OpenBLAS の 86%〜89% |
| q8 デコード（f32 デコード比） | 2.34 倍高速（各形状の中央値） |
| t2 デコード（f32 デコード比） | 4.06 倍高速（各形状の中央値） |

マシン: Ryzen 7 5700G（Zen 3、8 コア）、DDR4 デュアルチャネル、performance ガバナー。OpenBLAS 0.3.34（numpy 由来）、torch 2.14.1 CPU パス。各セル 5 回計測し、中央値を記載しています。

> 制約事項をお読みください (´ ˘ `)
> - 8 スレッドの大きな正方行列では OpenBLAS が上回ります。N 方向のキャッシュブロッキングが未実装であることが原因と考えられますが、プロファイルによる確認はまだ行っていません。
> - この CPU には VNNI がありません。そのため、ここでは int8 による fp32 に対する演算性能上の利点はありません。q8 と t2 の高速化は、重みのバイト数削減によるものです。
> - OpenBLAS は Zen 3 上で Haswell カーネルを使用しています。BLIS と MKL は未テストです。

## これは何ですか？

little-gemm は、小さな Python ラッパーを備えた C 言語の行列カーネルライブラリです。

- **カーネル。** f32、q8、t2 の重み形式、グループ化された Mixture-of-Experts カーネル、および OpenMP スレッドに対応しています。
- **ラッパー。** `little_gemm` パッケージが ctypes 経由でライブラリを読み込み、numpy 配列を受け取ります。

重みは一度だけパックします。その後は呼び出しごとに `Y` が numpy 配列として返されます。

| 形式 | 重み | スケール |
|---|---|---|
| `f32` | パック済み float32 パネル | なし |
| `q8` | int8 | 32 値ごとに fp16 スケール 1 つ |
| `t2` | 3 値（各 2 ビット） | 128 値ごとに fp16 スケール 1 つ |

## 動作要件

- AVX2、FMA、F16C を備えた x86-64 の Linux または Windows。
- CMake と OpenMP 5.1 対応の GCC 12 以降。Windows では UCRT 対応の MinGW-w64 GCC と Ninja を使用します。
- `uv`、Python 3.12。

## インストール (｀ω´)ゞ

### 1. ライブラリをビルドする

```bash
cmake -S . -B build && cmake --build build -j
```

`[100%] Built target little_gemm` と表示されます。ライブラリは `build/liblittle_gemm.so` に生成されます。

### 2. テストを実行する

```bash
uv run pytest tests -q
```

`272 passed, 2 skipped` と表示されます。

### Windows でのビルド

ビルド時のみ、MinGW-w64 の `bin` ディレクトリを `PATH` に追加します。

```bash
cmake -S . -B build -G Ninja && cmake --build build
uv run pytest tests -q
```

ライブラリは `build/little_gemm.dll` に生成されます。ビルド時にランタイムを静的リンクするため、この DLL が必要とするのは Windows システム DLL のみです。
MinGW の `bin` ディレクトリが `PATH` にない状態でも、Python から読み込めます。

## API

| 関数 | 機能 |
|---|---|
| `f32_pack(w)` | float32 の重み `[N, K]` をパネルにパック |
| `f32_gemm(x, packed, n, threads)` | パック済み重みで `x · wᵀ` を計算 |
| `q8_quantize(w)` | int8 コードと fp16 スケールを返却 |
| `q8_gemm(x, wq, ws, k, threads, deq)` | q8 行列積（`deq=True` で逆量子化後に f32 を実行） |
| `t2_quantize(w)`, `t2_pack(tern)` | 3 値コード化および 2 ビットパック |
| `t2_gemm(x, packed, ws, k, threads, deq)` | t2 行列積 |
| `moe_pack(...)`, `moe_grouped(...)` | Mixture-of-Experts 向けのグループ化エキスパート FFN |

一連の実行例です。リポジトリのルートから `PYTHONPATH=python` を付けて実行します。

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

ライブラリを読み込む前に、パッケージは `/proc/cpuinfo` の `flags` 行を確認します。不足しているフラグがある場合は、`ImportError` を送出して該当するフラグ名を表示します。
Windows では `IsProcessorFeaturePresent` で AVX2 の有無を確認し、存在しない場合は `ImportError` を送出します。

## 設定

| 設定 | 指定場所 | デフォルト |
|---|---|---|
| `LITTLE_GEMM_LIB` | 環境変数 | `build/liblittle_gemm.so`（Windows では `build/little_gemm.dll`） |
| `threads` | 各呼び出し | `1` |

## 開発

ベンチマークを再実行します。torch と OpenBLAS の行には `bench` グループが必要です。

```bash
uv run --group bench python bench/shapes.py --only littlest
uv run --group bench python bench/square.py
```

グラフを再描画するには `python docs/charts.py docs` を実行し、続いて各 SVG に対して `rsvg-convert -z 2` を実行します。

## ライセンス

ライセンスファイルはまだありません。Made with ♡
