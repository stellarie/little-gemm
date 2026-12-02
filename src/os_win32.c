#include "platform.h"

#include <malloc.h>
#include <stdatomic.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

/* omp_get_wtime ticks at 15.6 ms here, too coarse for a 5 ms probe. */
double little_os_now_s(void) {
    static _Atomic LONGLONG freq_hz = 0;
    LONGLONG f = atomic_load_explicit(&freq_hz, memory_order_relaxed);
    if (!f) {
        LARGE_INTEGER freq;
        QueryPerformanceFrequency(&freq);
        f = freq.QuadPart;
        atomic_store_explicit(&freq_hz, f, memory_order_relaxed);
    }
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)f;
}

void *little_os_aligned_alloc(size_t align, size_t bytes) {
    return _aligned_malloc(bytes, align);
}

void little_os_aligned_free(void *p) {
    _aligned_free(p);
}
