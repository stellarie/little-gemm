# little-gemm

CPU matrix kernels for small language models. The kernels compute `Y = X·Wᵀ` with AVX2 and FMA.

Weight formats:

- `f32`: packed float32 panels.
- `q8`: int8 values with one fp16 scale per 32 values.
- `t2`: ternary values in 2 bits with one scale per 128 values.

## Build

Requires Linux on x86-64 with AVX2, FMA and F16C, CMake, GCC 12 or newer with OpenMP 5.1 (`omp masked`), and `uv`.
The default CMake generator is enough.

```sh
cmake -S . -B build
cmake --build build -j
uv run pytest tests -q
```

The Python package `little_gemm` loads `build/liblittle_gemm.so` through ctypes.
Set `LITTLE_GEMM_LIB` to load another path.
Before it loads the library, the package reads the `flags` line of `/proc/cpuinfo`.
It raises `ImportError` and names each missing flag of `avx2`, `fma` and `f16c`.

The torch and OpenBLAS comparisons need the `bench` group.
`bench/shapes.py` runs both baselines. `bench/square.py` runs the square sweep:

```bash
uv run --group bench python bench/shapes.py --only littlest
uv run --group bench python bench/square.py
```
