cmake_minimum_required(VERSION 3.20)
project(little_gemm C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(LITTLE_GEMM_BUILD_TESTS "Build native C test suite" ON)
option(LITTLE_GEMM_BUILD_BENCH "Build native C benchmark suite" ON)

find_package(OpenMP REQUIRED COMPONENTS C)

if(WIN32)
  set(LITTLE_OS_SRC src/os_win32.c)
else()
  set(LITTLE_OS_SRC src/os_posix.c)
endif()

set(LITTLE_GEMM_SOURCES
  ${LITTLE_OS_SRC}
  src/scratch.c
  src/f32.c
  src/quant.c
  src/q8.c
  src/t2.c
  src/deq.c
  src/moe.c
  src/probe.c)

function(little_gemm_configure_target tgt)
  target_include_directories(${tgt} PUBLIC include)
  # Zen 3 has AVX2, FMA and F16C. It has no AVX-512 and no AVX-VNNI.
  if(MSVC)
    target_compile_options(${tgt} PRIVATE /O2 /arch:AVX2 /W4 /WX)
  else()
    target_compile_options(${tgt} PRIVATE
      -O3 -mavx2 -mfma -mf16c -Wall -Wextra -Werror)
  endif()
endfunction()

# Shared library (C ABI / FFI)
add_library(little_gemm SHARED ${LITTLE_GEMM_SOURCES})
little_gemm_configure_target(little_gemm)
if(WIN32)
  target_compile_definitions(little_gemm PRIVATE LITTLE_GEMM_BUILD)
  if(MSVC)
    target_link_libraries(little_gemm PRIVATE OpenMP::OpenMP_C)
  else()
    target_compile_options(little_gemm PRIVATE ${OpenMP_C_FLAGS})
    target_link_options(little_gemm PRIVATE ${OpenMP_C_FLAGS} -static)
  endif()
  set_target_properties(little_gemm PROPERTIES PREFIX "")
else()
  target_link_libraries(little_gemm PRIVATE OpenMP::OpenMP_C)
endif()
set_target_properties(little_gemm PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
  ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

# Static library (zero-DLL Rust FFI / native C linking)
add_library(little_gemm_static STATIC ${LITTLE_GEMM_SOURCES})
little_gemm_configure_target(little_gemm_static)
target_compile_definitions(little_gemm_static PUBLIC LITTLE_GEMM_STATIC)
if(WIN32 AND NOT MSVC)
  target_compile_options(little_gemm_static PRIVATE ${OpenMP_C_FLAGS})
  target_link_options(little_gemm_static INTERFACE ${OpenMP_C_FLAGS} -static)
else()
  target_link_libraries(little_gemm_static PUBLIC OpenMP::OpenMP_C)
endif()
set_target_properties(little_gemm_static PROPERTIES
  ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

if(LITTLE_GEMM_BUILD_TESTS)
  enable_testing()
  add_executable(little_gemm_test tests/test_little_gemm.c)
  target_link_libraries(little_gemm_test PRIVATE little_gemm_static)
  if(WIN32)
    target_link_libraries(little_gemm_test PRIVATE psapi)
  else()
    target_link_libraries(little_gemm_test PRIVATE m)
  endif()
  if(MSVC)
    target_compile_options(little_gemm_test PRIVATE /O2 /W4 /WX)
  else()
    target_compile_options(little_gemm_test PRIVATE -O2 -Wall -Wextra -Werror)
  endif()
  add_test(NAME little_gemm_test COMMAND little_gemm_test)
endif()

if(LITTLE_GEMM_BUILD_BENCH)
  add_executable(little_gemm_bench bench/bench_little_gemm.c)
  target_link_libraries(little_gemm_bench PRIVATE little_gemm_static)
  if(WIN32)
    target_link_libraries(little_gemm_bench PRIVATE psapi)
  else()
    target_link_libraries(little_gemm_bench PRIVATE m)
  endif()
  if(MSVC)
    target_compile_options(little_gemm_bench PRIVATE /O2 /W4 /WX)
  else()
    target_compile_options(little_gemm_bench PRIVATE -O2 -Wall -Wextra -Werror)
  endif()
endif()
