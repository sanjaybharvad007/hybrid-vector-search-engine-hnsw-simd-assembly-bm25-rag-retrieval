#ifndef VS_INTERNAL_H
#define VS_INTERNAL_H
#include "vsearch.h"

#include <atomic>
#include <cstdint>
#include <random>
#include <vector>

namespace vs {

typedef float (*distance_fn)(const float *, const float *, size_t);
float l2sq_scalar(const float *a, const float *b, size_t n);
int kernels_available();
int get_kernel();
int set_kernel(int kernel);
distance_fn distance();
distance_fn distance_for(int kernel);

struct Neighbor {
    float distance;
    int id;
    bool operator<(const Neighbor &o) const { return distance < o.distance || (distance == o.distance && id < o.id); }
    bool operator>(const Neighbor &o) const { return o < *this; }
};

// Hierarchical navigable small world graph (Malkov and Yashunin).
struct Index {
    int dim, m, m0, ef_construction;
    double level_multiplier;
    int entry = -1, top_level = -1;
    std::mt19937_64 rng;
    std::vector<float> vectors;                       // n * dim, row by row
    std::vector<int> levels;                          // top layer of each node
    std::vector<std::vector<std::vector<int>>> links; // links[node][layer] = neighbour ids
    mutable std::atomic<uint64_t> distance_count{0};

    Index(int dim, int m, int ef_construction, uint64_t seed);
    int size() const { return (int)levels.size(); }
    const float *vec(int id) const { return vectors.data() + (size_t)id * dim; }
    int add(const float *v);
    std::vector<Neighbor> search(const float *q, int k, int ef) const;
    std::vector<Neighbor> search_exact(const float *q, int k) const;

  private:
    int greedy(const float *q, int start, int from_level, int to_level, distance_fn dist, uint64_t &count) const;
    std::vector<Neighbor> search_layer(const float *q, int start, int ef, int layer, distance_fn dist, uint64_t &count) const;
    std::vector<int> select(const float *base, std::vector<Neighbor> candidates, int limit, distance_fn dist) const;
};

}  // namespace vs
#endif
