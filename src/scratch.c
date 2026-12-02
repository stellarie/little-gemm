#include "common.h"

int little_abi_version(void) { return LITTLE_ABI_VERSION; }

int little_max_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void *little_alloc(size_t bytes) {
    if (bytes == 0) bytes = 64;
    if (bytes > SIZE_MAX - 63) return NULL;
    bytes = (bytes + 63) & ~(size_t)63;
    return little_os_aligned_alloc(64, bytes);
}

void little_free(void *p) {
    little_os_aligned_free(p);
}

/* One cached arena. It avoids page faults from large malloc/free pairs on
 * every call. A concurrent second caller gets a private allocation. */
static atomic_flag g_busy = ATOMIC_FLAG_INIT;
static void *g_buf = NULL;
static size_t g_cap = 0;

void *little_scratch_get(size_t bytes, int *owned) {
    if (bytes == 0) bytes = 64;
    if (!atomic_flag_test_and_set(&g_busy)) {
        if (g_cap < bytes) {
            little_free(g_buf);
            g_buf = little_alloc(bytes);
            g_cap = g_buf ? bytes : 0;
        }
        if (!g_buf) {
            atomic_flag_clear(&g_busy);
            *owned = 0;
            return NULL;
        }
        *owned = 1;
        return g_buf;
    }
    *owned = 0;
    return little_alloc(bytes);
}

void little_scratch_put(void *p, int owned) {
    if (owned)
        atomic_flag_clear(&g_busy);
    else
        little_free(p);
}

void little_noop(int64_t a, int64_t b, int64_t c, int64_t d, int64_t e,
                 int64_t f, int64_t g) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g;
}
