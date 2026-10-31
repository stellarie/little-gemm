#ifndef LITTLE_PLATFORM_H
#define LITTLE_PLATFORM_H

#include <stddef.h>

/* One implementation per host: os_posix.c or os_win32.c. CMake picks it. */

/* Monotonic seconds with at least microsecond resolution. */
double little_os_now_s(void);

void *little_os_aligned_alloc(size_t align, size_t bytes);
void little_os_aligned_free(void *p);

#endif
