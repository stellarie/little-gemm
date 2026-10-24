cmake_minimum_required(VERSION 3.20)
project(little_gemm C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenMP REQUIRED COMPONENTS C)

add_library(little_gemm SHARED
  src/scratch.c
  src/f32.c
  src/quant.c
  src/q8.c
  src/t2.c
  src/deq.c
  src/moe.c
  src/probe.c)

target_include_directories(little_gemm PUBLIC include)
target_compile_definitions(little_gemm PRIVATE LITTLE_GEMM_BUILD)
# Zen 3 has AVX2, FMA and F16C. It has no AVX-512 and no AVX-VNNI.
target_compile_options(little_gemm PRIVATE
  -O3 -mavx2 -mfma -mf16c -Wall -Wextra -Werror)
target_link_libraries(little_gemm PRIVATE OpenMP::OpenMP_C)

if(WIN32)
  # Static runtime: the DLL loads from Python without the MinGW bin directory.
  target_link_options(little_gemm PRIVATE -static)
  set_target_properties(little_gemm PROPERTIES PREFIX "")
endif()

set_target_properties(little_gemm PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
