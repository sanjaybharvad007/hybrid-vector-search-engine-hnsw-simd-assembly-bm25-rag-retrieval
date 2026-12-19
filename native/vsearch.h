/* vsearch: approximate and exact nearest-neighbour search over float32 vectors.
 * A plain C interface so that Python (ctypes), Go (cgo) and anything else can use the same library.
 * Distances are squared Euclidean; on unit-length vectors that ranks exactly like cosine similarity. */
#ifndef VSEARCH_H
#define VSEARCH_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct vs_index vs_index;

enum { VS_KERNEL_SCALAR = 0, VS_KERNEL_AVX2 = 1, VS_KERNEL_ASM = 2 };

/* Which distance kernels this build and this CPU support (bit i set = kernel i usable). */
int vs_kernels_available(void);
/* Choose the kernel used by every index. Returns 0, or -1 if it is not available. */
int vs_set_kernel(int kernel);
int vs_get_kernel(void);
/* One squared distance with a given kernel; for tests and benchmarks. */
float vs_l2sq(int kernel, const float *a, const float *b, size_t n);

/* Nanoseconds per distance for one kernel at one dimension, timed inside the library so that the cost of
 * calling in from another language is not part of the number. Returns a negative value if unavailable. */
double vs_benchmark(int kernel, int dim, int iterations);

/* m: links per node per layer (layer 0 keeps 2m). ef_construction: candidate list size while building. */
vs_index *vs_create(int dim, int m, int ef_construction, uint64_t seed);
void vs_free(vs_index *index);
int vs_dim(const vs_index *index);
int vs_size(const vs_index *index);
/* Add n vectors stored row by row. Returns the id of the first one; ids are consecutive. */
int vs_add(vs_index *index, const float *vectors, int n);
/* Approximate search through the graph. ef >= k trades speed for recall. Returns how many results were written.
 * Safe to call from several threads at once as long as nobody is adding. */
int vs_search(const vs_index *index, const float *query, int k, int ef, int *ids, float *distances);
/* Exact search by scanning every vector: the ground truth that recall is measured against. */
int vs_search_exact(const vs_index *index, const float *query, int k, int *ids, float *distances);
/* Distance computations performed by searches since the index was created or loaded. */
uint64_t vs_distance_count(const vs_index *index);
/* Bytes used by vectors and by graph links. */
size_t vs_memory_bytes(const vs_index *index);
int vs_save(const vs_index *index, const char *path);          /* 0 on success */
vs_index *vs_load(const char *path);                           /* NULL on failure */

#ifdef __cplusplus
}
#endif
#endif
