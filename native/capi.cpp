// The C interface, and saving and loading an index.
#include "internal.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <new>

struct vs_index {
    vs::Index impl;
    vs_index(int dim, int m, int efc, uint64_t seed) : impl(dim, m, efc, seed) {}
};

static const char MAGIC[8] = {'V', 'S', 'H', 'N', 'S', 'W', '0', '1'};

extern "C" {

int vs_kernels_available(void) { return vs::kernels_available(); }
int vs_set_kernel(int kernel) { return vs::set_kernel(kernel); }
int vs_get_kernel(void) { return vs::get_kernel(); }

float vs_l2sq(int kernel, const float *a, const float *b, size_t n) {
    vs::distance_fn f = vs::distance_for(kernel);
    return f ? f(a, b, n) : -1.0f;
}

double vs_benchmark(int kernel, int dim, int iterations) {
    vs::distance_fn f = vs::distance_for(kernel);
    if (!f || dim <= 0 || iterations <= 0) return -1.0;
    const int pairs = 1024;                                   // rotate through many vectors, as a real search does
    std::vector<float> data((size_t)2 * pairs * dim);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> u(-1, 1);
    for (float &x : data) x = u(rng);
    volatile float sink = 0;
    double best = 1e300;
    for (int repeat = 0; repeat < 5; repeat++) {              // best of five: the least disturbed run
        auto t0 = std::chrono::steady_clock::now();
        float total = 0;
        for (int i = 0; i < iterations; i++) {
            int p = i & (pairs - 1);
            total += f(data.data() + (size_t)(2 * p) * dim, data.data() + (size_t)(2 * p + 1) * dim, dim);
        }
        sink = total;
        double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / iterations;
        if (ns < best) best = ns;
    }
    (void)sink;
    return best;
}

vs_index *vs_create(int dim, int m, int ef_construction, uint64_t seed) {
    if (dim <= 0 || m < 2 || ef_construction < 1) return nullptr;
    return new (std::nothrow) vs_index(dim, m, ef_construction, seed);
}

void vs_free(vs_index *index) { delete index; }
int vs_dim(const vs_index *index) { return index->impl.dim; }
int vs_size(const vs_index *index) { return index->impl.size(); }

int vs_add(vs_index *index, const float *vectors, int n) {
    int first = index->impl.size();
    for (int i = 0; i < n; i++) index->impl.add(vectors + (size_t)i * index->impl.dim);
    return first;
}

static int copy_out(const std::vector<vs::Neighbor> &found, int *ids, float *distances) {
    for (size_t i = 0; i < found.size(); i++) {
        ids[i] = found[i].id;
        if (distances) distances[i] = found[i].distance;
    }
    return (int)found.size();
}

int vs_search(const vs_index *index, const float *query, int k, int ef, int *ids, float *distances) {
    return copy_out(index->impl.search(query, k, ef), ids, distances);
}

int vs_search_exact(const vs_index *index, const float *query, int k, int *ids, float *distances) {
    return copy_out(index->impl.search_exact(query, k), ids, distances);
}

uint64_t vs_distance_count(const vs_index *index) { return index->impl.distance_count.load(); }

size_t vs_memory_bytes(const vs_index *index) {
    const vs::Index &ix = index->impl;
    size_t bytes = ix.vectors.size() * sizeof(float) + ix.levels.size() * sizeof(int);
    for (const auto &node : ix.links)
        for (const auto &layer : node) bytes += layer.size() * sizeof(int) + sizeof(layer);
    return bytes;
}

// File layout: magic, then int32 dim, m, ef_construction, n, entry, top_level, then the vectors, then for
// each node its level and, per layer, a count followed by that many neighbour ids. Little-endian.
int vs_save(const vs_index *index, const char *path) {
    const vs::Index &ix = index->impl;
    FILE *f = std::fopen(path, "wb");
    if (!f) return -1;
    int32_t header[6] = {ix.dim, ix.m, ix.ef_construction, ix.size(), ix.entry, ix.top_level};
    bool ok = std::fwrite(MAGIC, 1, 8, f) == 8 && std::fwrite(header, sizeof(int32_t), 6, f) == 6;
    ok = ok && std::fwrite(ix.vectors.data(), sizeof(float), ix.vectors.size(), f) == ix.vectors.size();
    for (int id = 0; ok && id < ix.size(); id++) {
        int32_t level = ix.levels[id];
        ok = std::fwrite(&level, sizeof(int32_t), 1, f) == 1;
        for (int layer = 0; ok && layer <= level; layer++) {
            const std::vector<int> &nb = ix.links[id][layer];
            int32_t count = (int32_t)nb.size();
            ok = std::fwrite(&count, sizeof(int32_t), 1, f) == 1 && std::fwrite(nb.data(), sizeof(int32_t), nb.size(), f) == nb.size();
        }
    }
    return (std::fclose(f) == 0 && ok) ? 0 : -1;
}

vs_index *vs_load(const char *path) {
    FILE *f = std::fopen(path, "rb");
    if (!f) return nullptr;
    char magic[8];
    int32_t h[6];
    if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, MAGIC, 8) != 0 || std::fread(h, sizeof(int32_t), 6, f) != 6 || h[0] <= 0 || h[1] < 2 || h[3] < 0) {
        std::fclose(f);
        return nullptr;
    }
    vs_index *index = new (std::nothrow) vs_index(h[0], h[1], h[2], 0);
    if (!index) {
        std::fclose(f);
        return nullptr;
    }
    vs::Index &ix = index->impl;
    int n = h[3];
    ix.entry = h[4];
    ix.top_level = h[5];
    ix.vectors.resize((size_t)n * ix.dim);
    bool ok = std::fread(ix.vectors.data(), sizeof(float), ix.vectors.size(), f) == ix.vectors.size();
    ix.levels.resize(n);
    ix.links.resize(n);
    for (int id = 0; ok && id < n; id++) {
        int32_t level;
        ok = std::fread(&level, sizeof(int32_t), 1, f) == 1 && level >= 0 && level < 64;
        if (!ok) break;
        ix.levels[id] = level;
        ix.links[id].resize(level + 1);
        for (int layer = 0; ok && layer <= level; layer++) {
            int32_t count;
            ok = std::fread(&count, sizeof(int32_t), 1, f) == 1 && count >= 0 && count <= 4 * ix.m;
            if (!ok) break;
            ix.links[id][layer].resize(count);
            ok = std::fread(ix.links[id][layer].data(), sizeof(int32_t), count, f) == (size_t)count;
            for (int nb : ix.links[id][layer]) ok = ok && nb >= 0 && nb < n;      // a corrupt file must not become a wild pointer
        }
    }
    std::fclose(f);
    if (!ok || (n > 0 && (ix.entry < 0 || ix.entry >= n))) {
        delete index;
        return nullptr;
    }
    return index;
}

}  // extern "C"
