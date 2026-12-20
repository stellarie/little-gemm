<div align="center">

# ♡ little-gemm ♡

**小規模言語モデル向けの、小さくて高速なネイティブ C11 CPU 行列カーネル~**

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

little-gemm は、Python に依存しないネイティブ C11 の AVX2 行列カーネルライブラリです。

- **カーネル。** f32、q8、t2 の重み形式、グループ化された Mixture-of-Experts カーネル、および OpenMP スレッドに対応しています。
- **ターゲット。** C ABI / FFI 向けの共有ライブラリ（`liblittle_gemm.so` または `little_gemm.dll`）と、DLL 不要のネイティブ C・Rust リンク向け静的ライブラリ（`LITTLE_GEMM_STATIC` 付きの `liblittle_gemm_static.a`）を提供します。

重みは一度だけパックまたは量子化します。その後は呼び出しごとに結果 `Y` を出力バッファへ書き込みます。

| 形式 | 重み | スケール |
|---|---|---|
| `f32` | パック済み float32 パネル | なし |
| `q8` | int8 | 32 値ごとに fp16 スケール 1 つ |
| `t2` | 3 値（各 2 ビット） | 128 値ごとに fp16 スケール 1 つ |

## 動作要件

- AVX2、FMA、F16C を備えた x86-64 の Linux または Windows。
- CMake 3.20 以降、Ninja、および OpenMP 5.1 対応の GCC 12 以降。
- Windows では UCRT 対応の MinGW-w64 GCC を使用します（ビルド時のみ `bin` ディレクトリを `PATH` に追加します）。

## インストール (｀ω´)ゞ

### 1. ライブラリをビルドする

```bash
cmake -S . -B build -G Ninja && cmake --build build
```

`build/liblittle_gemm.so`（Windows では `build/little_gemm.dll`）と `build/liblittle_gemm_static.a` が生成されます。Windows 版 DLL はランタイムを静的リンクするため、Windows システム DLL のみで動作します。

### 2. テストを実行する

```bash
ctest --test-dir build --output-on-failure
```

`100% tests passed out of 1` と表示されます。`tests/test_little_gemm.c` のネイティブ C テストスイートが、f32、q8、t2、MoE、境界条件、スレッド一貫性の 22 項目を検証します。

## API

`include/little_gemm.h` をインクルードします。`liblittle_gemm_static.a` とリンクする場合は `LITTLE_GEMM_STATIC` を定義します。

| 関数 | 機能 |
|---|---|
| `little_f32_packed_floats`、`little_f32_pack`、`little_f32_pack_mt` | float32 の重み `[N, K]` のサイズ算出とパネルへのパック |
| `little_f32_gemm`、`little_f32_gemv` | パック済み float32 重みで `X · Wᵀ` を計算 |
| `little_q8_quantize` | float32 重みを int8 コードと fp16 スケールへ量子化 |
| `little_q8_gemm`、`little_q8_gemm_deq` | q8 行列積（`_deq` は逆量子化後に f32 を実行） |
| `little_t2_quantize`、`little_t2_pack` | 3 値コード化および 2 ビットパック |
| `little_t2_gemm`、`little_t2_gemm_deq` | t2 行列積（`_deq` は逆量子化後に f32 を実行） |
| `little_moe_grouped`、`little_moe_grouped_save`、`little_moe_grouped_bwd` | Mixture-of-Experts 向けのグループ化エキスパート FFN（順伝播・逆伝播） |

C 言語での一連の実行例です。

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

| 設定 | 指定場所 | デフォルト |
|---|---|---|
| `LITTLE_GEMM_BUILD_TESTS` | CMake オプション | `ON` |
| `LITTLE_GEMM_BUILD_BENCH` | CMake オプション | `ON` |
| `LITTLE_GEMM_STATIC` | コンパイル定義 | `little_gemm_static` が設定 |
| `threads` | 各呼び出し | 呼び出し側が指定（`1` で OpenMP を省略） |

## 開発

ネイティブ C ベンチマークスイート（`bench/bench_little_gemm.c`）を実行します。

```bash
./build/little_gemm_bench
```

Windows では `.\build\little_gemm_bench.exe` を実行します。

## ライセンス

ライセンスファイルはまだありません。Made with ♡
