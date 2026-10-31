#include "platform.h"

#include <stdlib.h>
#include <time.h>

double little_os_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

void *little_os_aligned_alloc(size_t align, size_t bytes) {
    return aligned_alloc(align, bytes);
}

void little_os_aligned_free(void *p) {
    free(p);
}
