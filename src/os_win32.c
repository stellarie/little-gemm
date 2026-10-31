#include "platform.h"

#include <malloc.h>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

/* omp_get_wtime ticks at 15.6 ms here, too coarse for a 5 ms probe. */
double little_os_now_s(void) {
    static LARGE_INTEGER freq;
    LARGE_INTEGER c;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)freq.QuadPart;
}

void *little_os_aligned_alloc(size_t align, size_t bytes) {
    return _aligned_malloc(bytes, align);
}

void little_os_aligned_free(void *p) {
    _aligned_free(p);
}
