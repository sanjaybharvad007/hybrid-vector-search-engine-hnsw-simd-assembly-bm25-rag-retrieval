#include "internal.h"

#include <algorithm>
#include <cmath>
#include <queue>

namespace vs {

Index::Index(int dim_, int m_, int efc, uint64_t seed)
    : dim(dim_), m(m_), m0(2 * m_), ef_construction(efc), level_multiplier(1.0 / std::log((double)m_)), rng(seed) {}

// Per-thread "have I visited this node in this search" marks. A generation counter avoids clearing the
// array between searches.
struct Visited {
    std::vector<uint32_t> mark;
    uint32_t generation = 0;
    void begin(size_t n) {
        if (mark.size() < n) mark.resize(n, 0);
        if (++generation == 0) {
            std::fill(mark.begin(), mark.end(), 0);
            generation = 1;
        }
    }
    bool test_and_set(int id) {
        if (mark[id] == generation) return true;
        mark[id] = generation;
        return false;
    }
};
static thread_local Visited visited;

// Walk downhill on the upper layers: move to whichever neighbour is closer until none is.
int Index::greedy(const float *q, int start, int from_level, int to_level, distance_fn dist, uint64_t &count) const {
    int current = start;
    float best = dist(q, vec(current), dim);
    count++;
    for (int layer = from_level; layer > to_level; layer--) {
        bool moved = true;
        while (moved) {
            moved = false;
            for (int nb : links[current][layer]) {
                float d = dist(q, vec(nb), dim);
                count++;
                if (d < best) {
                    best = d;
                    current = nb;
                    moved = true;
                }
            }
        }
    }
    return current;
}

// Best-first search on one layer keeping the ef closest nodes seen. Returns them sorted, closest first.
std::vector<Neighbor> Index::search_layer(const float *q, int start, int ef, int layer, distance_fn dist, uint64_t &count) const {
    visited.begin(levels.size());
    std::priority_queue<Neighbor> best;                                                        // farthest on top
    std::priority_queue<Neighbor, std::vector<Neighbor>, std::greater<Neighbor>> frontier;     // closest on top
    float d0 = dist(q, vec(start), dim);
    count++;
    visited.test_and_set(start);
    best.push({d0, start});
    frontier.push({d0, start});
    while (!frontier.empty()) {
        Neighbor c = frontier.top();
        if (c.distance > best.top().distance && (int)best.size() >= ef) break;
        frontier.pop();
        for (int nb : links[c.id][layer]) {
            if (visited.test_and_set(nb)) continue;
            float d = dist(q, vec(nb), dim);
            count++;
            if ((int)best.size() < ef || d < best.top().distance) {
                best.push({d, nb});
                frontier.push({d, nb});
                if ((int)best.size() > ef) best.pop();
            }
        }
    }
    std::vector<Neighbor> out(best.size());
    for (size_t i = best.size(); i-- > 0;) {
        out[i] = best.top();
        best.pop();
    }
    return out;
}

// The neighbour-selection heuristic of the HNSW paper: take candidates closest first, but skip one that
// is closer to an already chosen neighbour than to the base point. This keeps links pointing in different
// directions, which is what lets the search cross between clusters.
std::vector<int> Index::select(const float *base, std::vector<Neighbor> candidates, int limit, distance_fn dist) const {
    (void)base;
    std::sort(candidates.begin(), candidates.end());
    std::vector<int> chosen, skipped;
    for (const Neighbor &c : candidates) {
        if ((int)chosen.size() >= limit) break;
        bool keep = true;
        for (int s : chosen) {
            if (dist(vec(c.id), vec(s), dim) < c.distance) {
                keep = false;
                break;
            }
        }
        (keep ? chosen : skipped).push_back(c.id);
    }
    for (int id : skipped) {                      // fill up with the skipped ones rather than leave links unused
        if ((int)chosen.size() >= limit) break;
        chosen.push_back(id);
    }
    return chosen;
}

int Index::add(const float *v) {
    distance_fn dist = distance();
    uint64_t count = 0;
    int id = size();
    vectors.insert(vectors.end(), v, v + dim);
    double u = std::uniform_real_distribution<double>(1e-12, 1.0)(rng);
    int level = (int)(-std::log(u) * level_multiplier);
    levels.push_back(level);
    links.emplace_back(level + 1);
    if (entry < 0) {
        entry = id;
        top_level = level;
        return id;
    }
    const float *q = vec(id);
    int current = entry;
    if (top_level > level) current = greedy(q, entry, top_level, level, dist, count);
    for (int layer = std::min(level, top_level); layer >= 0; layer--) {
        std::vector<Neighbor> found = search_layer(q, current, ef_construction, layer, dist, count);
        current = found[0].id;
        int limit = layer == 0 ? m0 : m;
        std::vector<int> chosen = select(q, found, m, dist);
        links[id][layer] = chosen;
        for (int nb : chosen) {                    // link back, and prune the neighbour if it now has too many
            std::vector<int> &theirs = links[nb][layer];
            theirs.push_back(id);
            if ((int)theirs.size() > limit) {
                std::vector<Neighbor> all;
                all.reserve(theirs.size());
                for (int t : theirs) all.push_back({dist(vec(nb), vec(t), dim), t});
                theirs = select(vec(nb), all, limit, dist);
            }
        }
    }
    if (level > top_level) {
        top_level = level;
        entry = id;
    }
    return id;
}

std::vector<Neighbor> Index::search(const float *q, int k, int ef) const {
    if (entry < 0 || k <= 0) return {};
    distance_fn dist = distance();
    uint64_t count = 0;
    int current = greedy(q, entry, top_level, 0, dist, count);
    std::vector<Neighbor> found = search_layer(q, current, std::max(ef, k), 0, dist, count);
    if ((int)found.size() > k) found.resize(k);
    distance_count.fetch_add(count, std::memory_order_relaxed);
    return found;
}

std::vector<Neighbor> Index::search_exact(const float *q, int k) const {
    distance_fn dist = distance();
    std::priority_queue<Neighbor> best;
    for (int id = 0; id < size(); id++) {
        Neighbor n{dist(q, vec(id), dim), id};
        if ((int)best.size() < k) best.push(n);
        else if (n < best.top()) {
            best.pop();
            best.push(n);
        }
    }
    std::vector<Neighbor> out(best.size());
    for (size_t i = best.size(); i-- > 0;) {
        out[i] = best.top();
        best.pop();
    }
    return out;
}

}  // namespace vs
