// Three implementations of the same distance, and the switch between them.
#include "internal.h"

#include <atomic>

#if defined(__x86_64__) && !defined(VS_NO_X86)
#include <immintrin.h>
#define VS_X86 1
extern "C" float vs_l2sq_asm(const float *a, const float *b, size_t n);
#endif

namespace vs {

// Compiled without auto-vectorisation (see the Makefile) so that it is an honest scalar baseline.
float l2sq_scalar(const float *a, const float *b, size_t n) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

#ifdef VS_X86
__attribute__((target("avx2,fma")))
float l2sq_avx2(const float *a, const float *b, size_t n) {
    __m256 acc1 = _mm256_setzero_ps(), acc2 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        acc1 = _mm256_fmadd_ps(d1, d1, acc1);
        acc2 = _mm256_fmadd_ps(d2, d2, acc2);
    }
    if (i + 8 <= n) {
        __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        acc1 = _mm256_fmadd_ps(d, d, acc1);
        i += 8;
    }
    acc1 = _mm256_add_ps(acc1, acc2);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc1), _mm256_extractf128_ps(acc1, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; i < n; i++) {
        float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

static bool cpu_has_avx2_fma() { return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); }
#endif

int kernels_available() {
    int mask = 1 << VS_KERNEL_SCALAR;
#ifdef VS_X86
    if (cpu_has_avx2_fma()) mask |= (1 << VS_KERNEL_AVX2) | (1 << VS_KERNEL_ASM);
#endif
    return mask;
}

static distance_fn pick(int kernel) {
#ifdef VS_X86
    if (kernel == VS_KERNEL_AVX2) return l2sq_avx2;
    if (kernel == VS_KERNEL_ASM) return vs_l2sq_asm;
#endif
    (void)kernel;
    return l2sq_scalar;
}

static int best_kernel() { return (kernels_available() & (1 << VS_KERNEL_AVX2)) ? VS_KERNEL_AVX2 : VS_KERNEL_SCALAR; }

static std::atomic<int> current{-1};

int get_kernel() {
    int k = current.load();
    if (k < 0) {
        k = best_kernel();
        current.store(k);
    }
    return k;
}

int set_kernel(int kernel) {
    if (kernel < 0 || kernel > 2 || !(kernels_available() & (1 << kernel))) return -1;
    current.store(kernel);
    return 0;
}

distance_fn distance() { return pick(get_kernel()); }
distance_fn distance_for(int kernel) { return (kernels_available() & (1 << kernel)) ? pick(kernel) : nullptr; }

}  // namespace vs
