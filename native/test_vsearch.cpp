// Tests for the native library. Plain asserts; `make test` builds and runs this.
#include "vsearch.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <set>
#include <thread>
#include <unistd.h>
#include <vector>

static int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
            failures++;                                                          \
        }                                                                        \
    } while (0)

static std::vector<float> random_unit(int n, int dim, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> g;
    std::vector<float> v((size_t)n * dim);
    for (int i = 0; i < n; i++) {
        float norm = 0;
        for (int j = 0; j < dim; j++) {
            v[(size_t)i * dim + j] = g(rng);
            norm += v[(size_t)i * dim + j] * v[(size_t)i * dim + j];
        }
        norm = std::sqrt(norm);
        for (int j = 0; j < dim; j++) v[(size_t)i * dim + j] /= norm;
    }
    return v;
}

static void test_kernels_agree() {
    int mask = vs_kernels_available();
    CHECK(mask & 1);
    std::mt19937_64 rng(1);
    std::uniform_real_distribution<float> u(-2, 2);
    for (size_t n : {0, 1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 257, 768, 1536}) {
        std::vector<float> a(n + 1), b(n + 1);
        for (size_t i = 0; i < n; i++) a[i] = u(rng), b[i] = u(rng);
        double exact = 0;
        for (size_t i = 0; i < n; i++) exact += (double)(a[i] - b[i]) * (a[i] - b[i]);
        for (int k = 0; k < 3; k++) {
            if (!(mask & (1 << k))) continue;
            float got = vs_l2sq(k, a.data(), b.data(), n);
            CHECK(std::fabs(got - exact) <= 1e-4 * (1 + exact));
        }
    }
    CHECK(vs_l2sq(7, nullptr, nullptr, 0) < 0);            // an unknown kernel is reported, not guessed
    CHECK(vs_set_kernel(9) == -1 && vs_set_kernel(VS_KERNEL_SCALAR) == 0 && vs_get_kernel() == VS_KERNEL_SCALAR);
    if (mask & (1 << VS_KERNEL_AVX2)) CHECK(vs_set_kernel(VS_KERNEL_AVX2) == 0);
}

static double recall_at(const vs_index *ix, const std::vector<float> &queries, int dim, int k, int ef) {
    int nq = (int)(queries.size() / dim), hit = 0;
    std::vector<int> got(k), truth(k);
    for (int q = 0; q < nq; q++) {
        int ng = vs_search(ix, queries.data() + (size_t)q * dim, k, ef, got.data(), nullptr);
        int nt = vs_search_exact(ix, queries.data() + (size_t)q * dim, k, truth.data(), nullptr);
        std::set<int> t(truth.begin(), truth.begin() + nt);
        for (int i = 0; i < ng; i++) hit += t.count(got[i]);
    }
    return (double)hit / (nq * k);
}

static void test_exact_search_is_sorted_and_correct() {
    int dim = 8, n = 500;
    std::vector<float> v = random_unit(n, dim, 2);
    vs_index *ix = vs_create(dim, 8, 50, 1);
    CHECK(vs_add(ix, v.data(), n) == 0 && vs_size(ix) == n && vs_dim(ix) == dim);
    int ids[10];
    float d[10];
    CHECK(vs_search_exact(ix, v.data() + 17 * dim, 10, ids, d) == 10);
    CHECK(ids[0] == 17 && d[0] < 1e-6);
    for (int i = 1; i < 10; i++) CHECK(d[i] >= d[i - 1]);
    CHECK(vs_search_exact(ix, v.data(), 1000, std::vector<int>(1000).data(), nullptr) == n);     // k larger than the index
    vs_free(ix);
}

static void test_recall_rises_with_ef() {
    int dim = 32, n = 5000;
    std::vector<float> v = random_unit(n, dim, 3), q = random_unit(200, dim, 4);
    vs_index *ix = vs_create(dim, 16, 100, 7);
    vs_add(ix, v.data(), n);
    double low = recall_at(ix, q, dim, 10, 10), high = recall_at(ix, q, dim, 10, 200);
    std::printf("  recall@10 on %d random %d-d vectors: ef=10 %.3f, ef=200 %.3f\n", n, dim, low, high);
    CHECK(high >= 0.98 && high >= low && low > 0.5);
    uint64_t before = vs_distance_count(ix);
    int ids[10];
    vs_search(ix, q.data(), 10, 50, ids, nullptr);
    uint64_t used = vs_distance_count(ix) - before;
    CHECK(used > 0 && used < (uint64_t)n / 2);                // the point of the graph: far fewer than n comparisons
    vs_free(ix);
}

static void test_every_kernel_gives_the_same_neighbours() {
    int dim = 24, n = 2000;
    std::vector<float> v = random_unit(n, dim, 5), q = random_unit(50, dim, 6);
    vs_index *ix = vs_create(dim, 12, 80, 3);
    vs_add(ix, v.data(), n);
    std::vector<std::vector<int>> results;
    for (int k = 0; k < 3; k++) {
        if (vs_set_kernel(k) != 0) continue;
        std::vector<int> all;
        for (int i = 0; i < 50; i++) {
            int ids[5];
            int got = vs_search_exact(ix, q.data() + (size_t)i * dim, 5, ids, nullptr);
            all.insert(all.end(), ids, ids + got);
        }
        results.push_back(all);
    }
    for (size_t i = 1; i < results.size(); i++) CHECK(results[i] == results[0]);
    vs_set_kernel((vs_kernels_available() & 2) ? VS_KERNEL_AVX2 : VS_KERNEL_SCALAR);
    vs_free(ix);
}

static void test_save_and_load() {
    int dim = 16, n = 1500;
    std::vector<float> v = random_unit(n, dim, 8), q = random_unit(30, dim, 9);
    vs_index *ix = vs_create(dim, 8, 60, 5);
    vs_add(ix, v.data(), n);
    const char *path = "/tmp/vsearch_test.idx";
    CHECK(vs_save(ix, path) == 0);
    vs_index *again = vs_load(path);
    CHECK(again && vs_size(again) == n && vs_dim(again) == dim && vs_memory_bytes(again) == vs_memory_bytes(ix));
    for (int i = 0; again && i < 30; i++) {
        int a[10], b[10];
        float da[10], db[10];
        int na = vs_search(ix, q.data() + (size_t)i * dim, 10, 40, a, da), nb = vs_search(again, q.data() + (size_t)i * dim, 10, 40, b, db);
        CHECK(na == nb);
        for (int j = 0; j < na; j++) CHECK(a[j] == b[j] && da[j] == db[j]);
    }
    vs_free(again);
    CHECK(vs_load("/tmp/does-not-exist.idx") == nullptr);
    FILE *f = std::fopen(path, "r+b");                        // corrupt the header: load must refuse, not crash
    std::fputc('X', f);
    std::fclose(f);
    CHECK(vs_load(path) == nullptr);
    CHECK(vs_save(ix, "/nonexistent-dir/x.idx") == -1);
    vs_free(ix);
}

static void test_truncated_file_is_refused() {
    int dim = 8, n = 300;
    std::vector<float> v = random_unit(n, dim, 10);
    vs_index *ix = vs_create(dim, 6, 40, 5);
    vs_add(ix, v.data(), n);
    const char *path = "/tmp/vsearch_trunc.idx";
    vs_save(ix, path);
    FILE *f = std::fopen(path, "rb");
    std::fseek(f, 0, SEEK_END);
    long size = std::ftell(f);
    std::fclose(f);
    CHECK(truncate(path, size / 2) == 0);
    CHECK(vs_load(path) == nullptr);
    vs_free(ix);
}

static void test_edge_cases() {
    CHECK(vs_create(0, 8, 10, 1) == nullptr && vs_create(4, 1, 10, 1) == nullptr);
    vs_index *ix = vs_create(4, 4, 10, 1);
    float q[4] = {1, 0, 0, 0};
    int ids[3];
    CHECK(vs_search(ix, q, 3, 10, ids, nullptr) == 0 && vs_search_exact(ix, q, 3, ids, nullptr) == 0);     // empty index
    vs_add(ix, q, 1);
    CHECK(vs_search(ix, q, 3, 10, ids, nullptr) == 1 && ids[0] == 0);                                      // fewer vectors than k
    float same[8] = {1, 0, 0, 0, 1, 0, 0, 0};
    vs_add(ix, same, 2);                                                                                   // exact duplicates
    CHECK(vs_search(ix, q, 3, 10, ids, nullptr) == 3);
    vs_free(ix);
}

static void test_concurrent_searches() {
    int dim = 16, n = 3000;
    std::vector<float> v = random_unit(n, dim, 11), q = random_unit(100, dim, 12);
    vs_index *ix = vs_create(dim, 12, 80, 2);
    vs_add(ix, v.data(), n);
    std::vector<std::vector<int>> expected(100, std::vector<int>(10));
    for (int i = 0; i < 100; i++) vs_search(ix, q.data() + (size_t)i * dim, 10, 60, expected[i].data(), nullptr);
    int wrong = 0;
    std::vector<std::thread> threads;
    std::vector<int> wrongs(4, 0);
    for (int t = 0; t < 4; t++)
        threads.emplace_back([&, t] {
            for (int rep = 0; rep < 20; rep++)
                for (int i = 0; i < 100; i++) {
                    int ids[10];
                    vs_search(ix, q.data() + (size_t)i * dim, 10, 60, ids, nullptr);
                    for (int j = 0; j < 10; j++) wrongs[t] += ids[j] != expected[i][j];
                }
        });
    for (auto &th : threads) th.join();
    for (int w : wrongs) wrong += w;
    CHECK(wrong == 0);
    vs_free(ix);
}

int main() {
    test_kernels_agree();
    test_exact_search_is_sorted_and_correct();
    test_recall_rises_with_ef();
    test_every_kernel_gives_the_same_neighbours();
    test_save_and_load();
    test_truncated_file_is_refused();
    test_edge_cases();
    test_concurrent_searches();
    std::printf(failures ? "%d FAILED\n" : "all native tests passed (kernels available: mask %d)\n", failures ? failures : vs_kernels_available());
    return failures ? 1 : 0;
}
