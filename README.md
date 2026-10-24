# little-gemm

CPU matrix kernels for small language models. The kernels compute `Y = X·Wᵀ` with AVX2 and FMA.

Weight formats:

- `f32`: packed float32 panels.
- `q8`: int8 values with one fp16 scale per 32 values.
- `t2`: ternary values in 2 bits with one scale per 128 values.

## Build

Requires CMake, Ninja, a C compiler with AVX2 and OpenMP, and `uv`.

```sh
cmake -S . -B build -G Ninja
cmake --build build
uv run pytest tests -q
```

The Python package `little_gemm` loads `build/little_gemm.dll` through ctypes.
