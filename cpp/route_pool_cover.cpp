#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <omp.h>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef ROUTE_POOL_WITH_HIGHS
#include "Highs.h"
#endif

namespace py = pybind11;

constexpr int MAX_MASK_WORDS = 16;
constexpr int MAX_MASK_CUSTOMERS = MAX_MASK_WORDS * 64;

struct Mask128 {
    uint64_t lo = 0;
    uint64_t hi = 0;
    uint64_t word2 = 0;
    uint64_t word3 = 0;
    std::array<uint64_t, MAX_MASK_WORDS - 4> high_words{};
    bool operator==(const Mask128 &other) const {
        return lo == other.lo && hi == other.hi
            && word2 == other.word2 && word3 == other.word3
            && high_words == other.high_words;
    }
};

struct MaskHash {
    size_t operator()(const Mask128 &mask) const noexcept {
        uint64_t x = mask.lo ^ (mask.hi + 0x9e3779b97f4a7c15ULL
                               + (mask.lo << 6) + (mask.lo >> 2));
        // Preserve the exact N<=128 hash and route ordering.  Higher words
        // only perturb states that actually contain customers above 128.
        if ((mask.word2 | mask.word3) != 0) {
            x ^= mask.word2 + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2);
            x ^= mask.word3 + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2);
        }
        for (uint64_t word : mask.high_words) {
            if (word != 0)
                x ^= word + 0x9e3779b97f4a7c15ULL + (x << 6) + (x >> 2);
        }
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return static_cast<size_t>(x);
    }
};

static inline uint64_t &mask_word(Mask128 &mask, int index) {
    if (index == 0) return mask.lo;
    if (index == 1) return mask.hi;
    if (index == 2) return mask.word2;
    if (index == 3) return mask.word3;
    if (index >= 4 && index < MAX_MASK_WORDS)
        return mask.high_words[static_cast<size_t>(index - 4)];
    throw std::out_of_range("customer-mask word index");
}

static inline uint64_t mask_word(const Mask128 &mask, int index) {
    if (index == 0) return mask.lo;
    if (index == 1) return mask.hi;
    if (index == 2) return mask.word2;
    if (index == 3) return mask.word3;
    if (index >= 4 && index < MAX_MASK_WORDS)
        return mask.high_words[static_cast<size_t>(index - 4)];
    throw std::out_of_range("customer-mask word index");
}

static inline bool overlaps(const Mask128 &a, const Mask128 &b) {
    for (int word = 0; word < MAX_MASK_WORDS; ++word)
        if ((mask_word(a, word) & mask_word(b, word)) != 0) return true;
    return false;
}

static inline Mask128 unite(const Mask128 &a, const Mask128 &b) {
    Mask128 result;
    for (int word = 0; word < MAX_MASK_WORDS; ++word)
        mask_word(result, word) = mask_word(a, word) | mask_word(b, word);
    return result;
}

static inline Mask128 difference_from_full(
    const Mask128 &full, const Mask128 &covered) {
    Mask128 result;
    for (int word = 0; word < MAX_MASK_WORDS; ++word)
        mask_word(result, word) = mask_word(full, word) ^ mask_word(covered, word);
    return result;
}

static inline bool empty_mask(const Mask128 &mask) {
    for (int word = 0; word < MAX_MASK_WORDS; ++word)
        if (mask_word(mask, word) != 0) return false;
    return true;
}

static inline bool outside_mask(const Mask128 &mask, const Mask128 &full) {
    for (int word = 0; word < MAX_MASK_WORDS; ++word)
        if ((mask_word(mask, word) & ~mask_word(full, word)) != 0) return true;
    return false;
}

static Mask128 full_mask_for(int n) {
    if (n < 1 || n > MAX_MASK_CUSTOMERS) {
        throw std::invalid_argument("native route-pool cover supports 1..1024 customers");
    }
    Mask128 result;
    const int words = (n + 63) / 64;
    for (int word = 0; word < words; ++word) {
        const int bits = std::min(64, n - word * 64);
        mask_word(result, word) = bits == 64 ? ~uint64_t{0}
                                             : ((uint64_t{1} << bits) - 1);
    }
    return result;
}

template <typename Function>
static void for_each_bit(const Mask128 &mask, const Function &fn) {
    for (int word = 0; word < MAX_MASK_WORDS; ++word) {
        uint64_t bits = mask_word(mask, word);
        while (bits) {
            const int bit = __builtin_ctzll(bits);
            fn(bit + word * 64);
            bits &= bits - 1;
        }
    }
}

struct Route {
    Mask128 mask;
    double cost;
    double bound = 0.0;
    int64_t source = 0, begin = 0, end = 0;
};

struct PoolBuildResult {
    std::vector<Route> routes;
    std::vector<Mask128> incumbent_masks;
    double source_cost = 0.0;
    uint64_t extracted_routes = 0;
};
static PoolBuildResult build_one_route_pool(
    int64_t instance,
    const int64_t *permutation_ptr,
    const bool *starts_ptr,
    const double *coordinates_ptr,
    const double *route_costs_ptr,
    bool use_route_costs,
    const int64_t *order_ptr,
    int64_t instances,
    int64_t total_candidates,
    int64_t n_customers,
    int64_t base_batch,
    int64_t coordinate_nodes,
    int64_t coordinate_dims,
    int pool_size,
    int augmentations,
    bool is_open,
    int max_unique_routes,
    const Mask128 &full_mask) {
    PoolBuildResult output;
    output.routes.reserve(static_cast<size_t>(pool_size) * 12);
    std::unordered_map<Mask128, size_t, MaskHash> route_index;
    route_index.reserve(static_cast<size_t>(pool_size) * 16);
    for (int rank = 0; rank < pool_size; ++rank) {
        const int64_t candidate = order_ptr[instance * total_candidates + rank];
        if (candidate < 0 || candidate >= total_candidates) {
            output.source_cost = std::numeric_limits<double>::quiet_NaN();
            break;
        }
        const int64_t sample = candidate / augmentations;
        const int augmentation = static_cast<int>(candidate % augmentations);
        const int64_t flat = sample * base_batch
                             + static_cast<int64_t>(augmentation) * instances
                             + instance;
        const int64_t data_index = static_cast<int64_t>(augmentation) * instances
                                   + instance;
        const int64_t *permutation = permutation_ptr + flat * n_customers;
        const bool *starts = starts_ptr + flat * n_customers;
        if (!starts[0]) {
            output.source_cost = std::numeric_limits<double>::quiet_NaN();
            break;
        }
        const double *xy = use_route_costs ? nullptr : coordinates_ptr
            + data_index * coordinate_nodes * coordinate_dims;
        const double *candidate_route_costs = use_route_costs
            ? route_costs_ptr + flat * n_customers
            : nullptr;
        Mask128 candidate_union{};
        double candidate_cost = 0.0;
        bool candidate_valid = true;
        int64_t begin = 0;
        while (begin < n_customers) {
            int64_t end = begin + 1;
            while (end < n_customers && !starts[end]) ++end;
            Mask128 route_mask{};
            double cost = 0.0;
            int previous = 0;
            for (int64_t position = begin; position < end; ++position) {
                const int64_t customer = permutation[position];
                if (customer < 1 || customer > n_customers) {
                    candidate_valid = false;
                    break;
                }
                const int bit = static_cast<int>(customer - 1);
                const uint64_t bit_mask = uint64_t{1} << (bit & 63);
                uint64_t &word = mask_word(route_mask, bit >> 6);
                if (word & bit_mask) {
                    candidate_valid = false;
                    break;
                }
                word |= bit_mask;
                if (!use_route_costs) {
                    const double dx = xy[previous * coordinate_dims]
                                      - xy[customer * coordinate_dims];
                    const double dy = xy[previous * coordinate_dims + 1]
                                      - xy[customer * coordinate_dims + 1];
                    cost += std::sqrt(dx * dx + dy * dy);
                }
                previous = static_cast<int>(customer);
            }
            if (!candidate_valid) break;
            if (use_route_costs) {
                cost = candidate_route_costs[end - 1];
                if (!std::isfinite(cost) || cost < 0.0) {
                    candidate_valid = false;
                    break;
                }
            } else if (!is_open) {
                const double dx = xy[previous * coordinate_dims] - xy[0];
                const double dy = xy[previous * coordinate_dims + 1] - xy[1];
                cost += std::sqrt(dx * dx + dy * dy);
            }
            if (overlaps(candidate_union, route_mask)) {
                candidate_valid = false;
                break;
            }
            candidate_union = unite(candidate_union, route_mask);
            candidate_cost += cost;
            ++output.extracted_routes;
            if (rank == 0) output.incumbent_masks.push_back(route_mask);
            auto found = route_index.find(route_mask);
            if (found == route_index.end()) {
                if (max_unique_routes > 0
                    && static_cast<int>(output.routes.size()) >= max_unique_routes) {
                    if (rank == 0) {
                        candidate_valid = false;
                        break;
                    }
                } else {
                    route_index.emplace(route_mask, output.routes.size());
                    output.routes.push_back({route_mask, cost, 0.0, flat, begin, end});
                }
            } else if (cost < output.routes[found->second].cost) {
                output.routes[found->second] = {route_mask, cost, 0.0, flat, begin, end};
            }
            begin = end;
        }
        if (!candidate_valid || !(candidate_union == full_mask)) {
            output.routes.clear();
            output.incumbent_masks.clear();
            output.source_cost = std::numeric_limits<double>::quiet_NaN();
            break;
        }
        if (rank == 0) output.source_cost = candidate_cost;
    }
    return output;
}


struct ExactCoreResult {
    double cost = 0.0;
    std::vector<Mask128> selected_masks;
    uint64_t expanded_states = 0;
    bool proven_optimal = false;
    double seconds = 0.0;
};

static inline int mask_cardinality(const Mask128 &mask) {
    int cardinality = 0;
    for (int word = 0; word < MAX_MASK_WORDS; ++word)
        cardinality += __builtin_popcountll(mask_word(mask, word));
    return cardinality;
}


struct CustomerPriceResult {
    std::vector<double> prices;
    double objective = 0.0;
    double seconds = 0.0;
    bool used_lp = false;
    bool fallback = false;
};

static CustomerPriceResult compute_share_customer_prices(
    const std::vector<Route> &routes, int n_customers) {
    CustomerPriceResult result;
    result.prices.assign(static_cast<size_t>(n_customers),
                         std::numeric_limits<double>::infinity());
    for (const Route &route : routes) {
        const int cardinality = mask_cardinality(route.mask);
        if (cardinality <= 0 || !std::isfinite(route.cost) || route.cost < 0.0)
            throw std::invalid_argument("invalid route in customer-price model");
        const double share = route.cost / cardinality;
        for_each_bit(route.mask, [&](int customer) {
            result.prices[customer] = std::min(result.prices[customer], share);
        });
    }
    for (double price : result.prices) {
        if (!std::isfinite(price))
            throw std::invalid_argument("route pool does not cover every customer");
        result.objective += price;
    }
    return result;
}

#ifdef ROUTE_POOL_WITH_HIGHS
static bool compute_highs_customer_prices(
    const std::vector<Route> &routes,
    int n_customers,
    bool unrestricted_prices,
    CustomerPriceResult &result) {
    const auto started = std::chrono::steady_clock::now();
    HighsLp lp;
    lp.num_col_ = static_cast<HighsInt>(n_customers);
    lp.num_row_ = static_cast<HighsInt>(routes.size());
    lp.col_cost_.assign(static_cast<size_t>(n_customers), 1.0);
    // The exact-cover master problem uses equality constraints, hence its
    // dual customer prices are free. Keeping prices nonnegative recovers the
    // weaker set-cover relaxation and remains available as bound_method="lp".
    lp.col_lower_.assign(
        static_cast<size_t>(n_customers),
        unrestricted_prices ? -kHighsInf : 0.0);
    lp.col_upper_.assign(static_cast<size_t>(n_customers), kHighsInf);
    lp.row_lower_.assign(routes.size(), -kHighsInf);
    lp.row_upper_.reserve(routes.size());
    lp.sense_ = ObjSense::kMaximize;
    lp.offset_ = 0.0;
    lp.a_matrix_.format_ = MatrixFormat::kRowwise;
    lp.a_matrix_.num_col_ = lp.num_col_;
    lp.a_matrix_.num_row_ = lp.num_row_;
    for (const Route &route : routes) {
        if (!std::isfinite(route.cost) || route.cost < 0.0) return false;
        lp.row_upper_.push_back(route.cost);
    }
    size_t nonzeros = 0;
    for (const Route &route : routes)
        nonzeros += static_cast<size_t>(mask_cardinality(route.mask));
    lp.a_matrix_.start_.reserve(routes.size() + 1);
    lp.a_matrix_.index_.reserve(nonzeros);
    lp.a_matrix_.value_.reserve(nonzeros);
    lp.a_matrix_.start_ = {0};
    for (const Route &route : routes) {
        for_each_bit(route.mask, [&](int customer) {
            lp.a_matrix_.index_.push_back(static_cast<HighsInt>(customer));
            lp.a_matrix_.value_.push_back(1.0);
        });
        lp.a_matrix_.start_.push_back(
            static_cast<HighsInt>(lp.a_matrix_.index_.size()));
    }

    Highs highs;
    if (highs.setOptionValue("output_flag", false) == HighsStatus::kError
        || highs.setOptionValue("threads", 1) == HighsStatus::kError
        || highs.setOptionValue("parallel", "off") == HighsStatus::kError
        || highs.setOptionValue("solver", "simplex") == HighsStatus::kError
        || highs.passModel(std::move(lp)) == HighsStatus::kError
        || highs.run() == HighsStatus::kError
        || highs.getModelStatus() != HighsModelStatus::kOptimal) {
        result.seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
        return false;
    }
    const HighsSolution &solution = highs.getSolution();
    if (!solution.value_valid
        || solution.col_value.size() != static_cast<size_t>(n_customers)) {
        result.seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
        return false;
    }

    result.prices.resize(static_cast<size_t>(n_customers));
    for (int customer = 0; customer < n_customers; ++customer) {
        const double value = solution.col_value[static_cast<size_t>(customer)];
        if (!std::isfinite(value)) return false;
        result.prices[static_cast<size_t>(customer)] = value;
    }

    // Project numerical LP output into the strict dual-feasible interior so
    // that roundoff can never make branch-and-bound prune an optimal branch.
    double maximum_ratio = 0.0;
    for (const Route &route : routes) {
        double route_price = 0.0;
        for_each_bit(route.mask, [&](int customer) {
            route_price += result.prices[static_cast<size_t>(customer)];
        });
        if (route.cost <= 0.0) {
            if (route_price > 0.0) return false;
        } else {
            maximum_ratio = std::max(maximum_ratio, route_price / route.cost);
        }
    }
    constexpr double safety_margin = 1e-10;
    const double divisor = std::max(1.0, maximum_ratio) / (1.0 - safety_margin);
    result.objective = 0.0;
    for (double &price : result.prices) {
        price /= divisor;
        result.objective += price;
    }
    for (const Route &route : routes) {
        double route_price = 0.0;
        for_each_bit(route.mask, [&](int customer) {
            route_price += result.prices[static_cast<size_t>(customer)];
        });
        if (route_price > route.cost + 1e-12 * std::max(1.0, route.cost))
            return false;
    }
    result.used_lp = true;
    result.seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    return true;
}
#endif

static CustomerPriceResult compute_customer_prices(
    const std::vector<Route> &routes,
    int n_customers,
    const std::string &bound_method) {
    if (bound_method == "share")
        return compute_share_customer_prices(routes, n_customers);
    const bool unrestricted_prices = bound_method == "lp_eq";
#ifdef ROUTE_POOL_WITH_HIGHS
    CustomerPriceResult lp_result;
    if (compute_highs_customer_prices(
            routes, n_customers, unrestricted_prices, lp_result))
        return lp_result;
    CustomerPriceResult fallback = compute_share_customer_prices(routes, n_customers);
    fallback.seconds = lp_result.seconds;
    fallback.fallback = true;
    return fallback;
#else
    CustomerPriceResult fallback = compute_share_customer_prices(routes, n_customers);
    fallback.fallback = true;
    return fallback;
#endif
}

static ExactCoreResult solve_exact_core(
    const std::vector<Route> &routes,
    int n_customers,
    const std::vector<Mask128> &incumbent_masks,
    const std::vector<double> &customer_prices,
    double time_limit,
    uint64_t node_limit) {
    const Mask128 full_mask = full_mask_for(n_customers);
    if (customer_prices.size() != static_cast<size_t>(n_customers))
        throw std::invalid_argument("customer-price length mismatch");
    std::unordered_map<Mask128, size_t, MaskHash> route_index;
    route_index.reserve(routes.size() * 2);
    for (size_t index = 0; index < routes.size(); ++index)
        route_index.emplace(routes[index].mask, index);
    std::vector<size_t> incidence_offsets(static_cast<size_t>(n_customers) + 1, 0);
    std::vector<double> route_bounds(routes.size(), 0.0);
    for (size_t index = 0; index < routes.size(); ++index) {
        for_each_bit(routes[index].mask, [&](int customer) {
            ++incidence_offsets[static_cast<size_t>(customer) + 1];
            route_bounds[index] += customer_prices[customer];
        });
    }
    for (int customer = 0; customer < n_customers; ++customer) {
        if (incidence_offsets[static_cast<size_t>(customer) + 1] == 0)
            throw std::invalid_argument("route pool does not cover every customer");
        incidence_offsets[static_cast<size_t>(customer) + 1]
            += incidence_offsets[static_cast<size_t>(customer)];
    }
    std::vector<int> incidence(incidence_offsets.back());
    std::vector<size_t> incidence_cursor = incidence_offsets;
    for (size_t index = 0; index < routes.size(); ++index) {
        for_each_bit(routes[index].mask, [&](int customer) {
            incidence[incidence_cursor[static_cast<size_t>(customer)]++]
                = static_cast<int>(index);
        });
    }
    const size_t route_words = (routes.size() + 63) / 64;
    std::vector<uint64_t> customer_route_bits(
        static_cast<size_t>(n_customers) * route_words, 0);
    for (int customer = 0; customer < n_customers; ++customer) {
        uint64_t *bits = customer_route_bits.data()
            + static_cast<size_t>(customer) * route_words;
        for (size_t position = incidence_offsets[static_cast<size_t>(customer)];
             position < incidence_offsets[static_cast<size_t>(customer) + 1];
             ++position) {
            const size_t route_index = static_cast<size_t>(incidence[position]);
            bits[route_index >> 6] |= uint64_t{1} << (route_index & 63);
        }
    }
    std::vector<uint64_t> route_conflicts(routes.size() * route_words, 0);
    for (size_t route_index_value = 0; route_index_value < routes.size();
         ++route_index_value) {
        uint64_t *conflicts = route_conflicts.data() + route_index_value * route_words;
        for_each_bit(routes[route_index_value].mask, [&](int customer) {
            const uint64_t *bits = customer_route_bits.data()
                + static_cast<size_t>(customer) * route_words;
            for (size_t word = 0; word < route_words; ++word)
                conflicts[word] |= bits[word];
        });
    }
    for (int customer = 0; customer < n_customers; ++customer) {
        auto begin = incidence.begin() + static_cast<std::ptrdiff_t>(
            incidence_offsets[static_cast<size_t>(customer)]);
        auto end = incidence.begin() + static_cast<std::ptrdiff_t>(
            incidence_offsets[static_cast<size_t>(customer) + 1]);
        std::sort(begin, end, [&](int left, int right) {
            const double reduced_left = routes[left].cost - route_bounds[left];
            const double reduced_right = routes[right].cost - route_bounds[right];
            if (reduced_left != reduced_right) return reduced_left < reduced_right;
            if (routes[left].cost != routes[right].cost) return routes[left].cost < routes[right].cost;
            return MaskHash{}(routes[left].mask) < MaskHash{}(routes[right].mask);
        });
    }
    Mask128 incumbent_union{};
    double best_cost = 0.0;
    std::vector<int> best_selected;
    best_selected.reserve(incumbent_masks.size());
    for (const Mask128 &mask : incumbent_masks) {
        auto found = route_index.find(mask);
        if (found == route_index.end() || overlaps(incumbent_union, mask))
            throw std::invalid_argument("invalid incumbent partition");
        incumbent_union = unite(incumbent_union, mask);
        best_selected.push_back(static_cast<int>(found->second));
        best_cost += routes[found->second].cost;
    }
    if (!(incumbent_union == full_mask))
        throw std::invalid_argument("incumbent does not cover every customer");
    std::vector<int> selected;
    selected.reserve(static_cast<size_t>(n_customers));
    std::unordered_map<Mask128, double, MaskHash> best_cost_for_mask;
    best_cost_for_mask.reserve(16384);
    best_cost_for_mask.emplace(Mask128{}, 0.0);
    double initial_bound = 0.0;
    for (double price : customer_prices) initial_bound += price;
    const auto started = std::chrono::steady_clock::now();
    uint64_t expanded = 0;
    bool stopped = false;
    constexpr double tolerance = 1e-12;
    std::vector<uint64_t> active_stack(
        (static_cast<size_t>(n_customers) + 1) * route_words, 0);
    uint64_t *root_active = active_stack.data();
    std::fill(root_active, root_active + route_words, ~uint64_t{0});
    if ((routes.size() & 63) != 0)
        root_active[route_words - 1] = (uint64_t{1} << (routes.size() & 63)) - 1;

    auto search = [&](auto &&self, Mask128 covered, double cost,
                      double remaining_bound, int depth) -> void {
        if (stopped) return;
        ++expanded;
        if (node_limit > 0 && expanded > node_limit) {
            stopped = true;
            return;
        }
        if (time_limit > 0 && (expanded & 255ULL) == 0) {
            const double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count();
            if (elapsed > time_limit) {
                stopped = true;
                return;
            }
        }
        if (cost + remaining_bound + tolerance >= best_cost) return;
        if (covered == full_mask) {
            best_cost = cost;
            best_selected = selected;
            return;
        }
        int chosen_customer = -1;
        size_t chosen_count = std::numeric_limits<size_t>::max();
        Mask128 uncovered = difference_from_full(full_mask, covered);
        bool dead_end = false;
        // Any completion containing route r has the dual lower bound
        //   cost + remaining_bound + (c_r - sum_{i in r} pi_i).
        // Routes whose reduced cost closes the incumbent gap therefore cannot
        // participate in a strictly improving solution.  Keep MRV unchanged
        // (important for finding good incumbents early), but fix such routes
        // before recursion instead of creating a child that immediately fails
        // the same lower-bound test.
        const double reduced_cost_gap = best_cost - cost - remaining_bound;
        const uint64_t *active = active_stack.data()
            + static_cast<size_t>(depth) * route_words;
        for_each_bit(uncovered, [&](int customer) {
            if (dead_end) return;
            size_t compatible_count = 0;
            const uint64_t *customer_bits = customer_route_bits.data()
                + static_cast<size_t>(customer) * route_words;
            for (size_t word = 0; word < route_words; ++word)
                compatible_count += static_cast<size_t>(
                    __builtin_popcountll(active[word] & customer_bits[word]));
            if (compatible_count == 0) {
                dead_end = true;
                return;
            }
            if (compatible_count < chosen_count) {
                chosen_count = compatible_count;
                chosen_customer = customer;
            }
        });
        if (dead_end || chosen_customer < 0) return;
        for (size_t position = incidence_offsets[static_cast<size_t>(chosen_customer)];
             position < incidence_offsets[static_cast<size_t>(chosen_customer) + 1];
             ++position) {
            const int index = incidence[position];
            const Route &route = routes[index];
            const size_t route_index_value = static_cast<size_t>(index);
            if ((active[route_index_value >> 6]
                 & (uint64_t{1} << (route_index_value & 63))) == 0) continue;
            const double reduced_cost = route.cost - route_bounds[index];
            if (reduced_cost + tolerance >= reduced_cost_gap) {
                break;
            }
            const Mask128 new_covered = unite(covered, route.mask);
            const double new_cost = cost + route.cost;
            const double new_remaining_bound
                = remaining_bound - route_bounds[index];
            if (new_cost + new_remaining_bound + tolerance >= best_cost)
                continue;
            auto found = best_cost_for_mask.find(new_covered);
            if (found != best_cost_for_mask.end()
                && new_cost + tolerance >= found->second) continue;
            best_cost_for_mask[new_covered] = new_cost;
            selected.push_back(index);
            uint64_t *child_active = active_stack.data()
                + static_cast<size_t>(depth + 1) * route_words;
            const uint64_t *conflicts = route_conflicts.data()
                + route_index_value * route_words;
            for (size_t word = 0; word < route_words; ++word)
                child_active[word] = active[word] & ~conflicts[word];
            self(self, new_covered, new_cost,
                 new_remaining_bound, depth + 1);
            selected.pop_back();
            if (stopped) return;
        }
    };
    search(search, Mask128{}, 0.0, initial_bound, 0);
    ExactCoreResult result;
    result.cost = best_cost;
    result.expanded_states = expanded;
    result.proven_optimal = !stopped;
    result.seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    result.selected_masks.reserve(best_selected.size());
    Mask128 audited_union{};
    double audited_cost = 0.0;
    for (int index : best_selected) {
        const Route &route = routes[static_cast<size_t>(index)];
        if (overlaps(audited_union, route.mask))
            throw std::runtime_error("exact-cover result contains overlapping routes");
        audited_union = unite(audited_union, route.mask);
        audited_cost += route.cost;
        result.selected_masks.push_back(route.mask);
    }
    if (!(audited_union == full_mask))
        throw std::runtime_error("exact-cover result does not cover every customer");
    if (std::abs(audited_cost - best_cost)
        > 1e-10 * std::max(1.0, std::abs(best_cost)))
        throw std::runtime_error("exact-cover result cost audit failed");
    return result;
}

py::dict solve_route_pools_fused_native(
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> permutations,
    py::array_t<bool, py::array::c_style | py::array::forcecast> route_starts,
    py::array_t<double, py::array::c_style | py::array::forcecast> coordinates,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> candidate_order,
    int pool_size,
    int augmentations,
    int num_threads,
    double time_limit,
    uint64_t node_limit,
    const std::string &bound_method,
    bool is_open,
    int max_unique_routes) {
    const auto permutation_info = permutations.request();
    const auto starts_info = route_starts.request();
    const auto coordinates_info = coordinates.request();
    const auto order_info = candidate_order.request();
    if (permutation_info.ndim != 2 || starts_info.ndim != 2
        || (coordinates_info.ndim != 2 && coordinates_info.ndim != 3)
        || order_info.ndim != 2
        || permutation_info.shape != starts_info.shape)
        throw std::invalid_argument("invalid fused route-pool input ranks or shapes");
    const int64_t instances = order_info.shape[0];
    const int64_t total_candidates = order_info.shape[1];
    const int64_t n_customers = permutation_info.shape[1];
    if (instances < 1 || n_customers < 1
        || n_customers > MAX_MASK_CUSTOMERS
        || augmentations < 1 || pool_size < 1 || pool_size > total_candidates
        || num_threads < 1 || num_threads > 25 || max_unique_routes < 0)
        throw std::invalid_argument("invalid fused route-pool dimensions or parameters");
    if (bound_method != "share" && bound_method != "lp"
        && bound_method != "lp_eq")
        throw std::invalid_argument(
            "bound_method must be 'share', 'lp', or 'lp_eq'");
    const bool use_route_costs = coordinates_info.ndim == 2;
    const int64_t base_batch = instances * augmentations;
    if ((use_route_costs && coordinates_info.shape != permutation_info.shape)
        || (!use_route_costs
            && (coordinates_info.shape[0] != base_batch
                || coordinates_info.shape[1] < n_customers + 1
                || coordinates_info.shape[2] < 2))
        || permutation_info.shape[0] % base_batch != 0)
        throw std::invalid_argument("coordinates or candidate batch is incompatible");
    const int64_t samples = permutation_info.shape[0] / base_batch;
    if (samples * augmentations != total_candidates)
        throw std::invalid_argument("candidate order width does not match samples*augmentations");

    const auto *permutation_ptr = static_cast<const int64_t *>(permutation_info.ptr);
    const auto *starts_ptr = static_cast<const bool *>(starts_info.ptr);
    const auto *coordinates_ptr = use_route_costs
        ? nullptr : static_cast<const double *>(coordinates_info.ptr);
    const auto *route_costs_ptr = use_route_costs
        ? static_cast<const double *>(coordinates_info.ptr) : nullptr;
    const auto *order_ptr = static_cast<const int64_t *>(order_info.ptr);
    const int64_t coordinate_nodes = use_route_costs ? 0 : coordinates_info.shape[1];
    const int64_t coordinate_dims = use_route_costs ? 0 : coordinates_info.shape[2];
    const Mask128 full_mask = full_mask_for(static_cast<int>(n_customers));
    struct FusedResult {
        PoolBuildResult pool;
        CustomerPriceResult prices;
        ExactCoreResult exact;
    };
    std::vector<FusedResult> results(static_cast<size_t>(instances));
    const auto total_started = std::chrono::steady_clock::now();
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(dynamic) num_threads(num_threads)
        for (int64_t instance = 0; instance < instances; ++instance) {
            PoolBuildResult pool = build_one_route_pool(
                instance, permutation_ptr, starts_ptr, coordinates_ptr,
                route_costs_ptr, use_route_costs, order_ptr,
                instances, total_candidates, n_customers, base_batch,
                coordinate_nodes, coordinate_dims, pool_size, augmentations,
                is_open, max_unique_routes, full_mask);
            if (!std::isfinite(pool.source_cost) || pool.routes.empty()) continue;
            CustomerPriceResult prices = compute_customer_prices(
                pool.routes, static_cast<int>(n_customers), bound_method);
            ExactCoreResult exact = solve_exact_core(
                pool.routes, static_cast<int>(n_customers), pool.incumbent_masks,
                prices.prices, time_limit, node_limit);
            results[static_cast<size_t>(instance)] = {
                std::move(pool), std::move(prices), std::move(exact)};
        }
    }

    py::array_t<double> costs(instances), source_costs(instances), search_seconds(instances);
    py::array_t<double> lp_seconds(instances), bound_objectives(instances);
    py::array_t<uint64_t> expanded_states(instances);
    py::array_t<bool> proven_optimal(instances), lp_fallback(instances);
    py::array_t<int32_t> unique_counts(instances), selected_counts(instances);
    py::array_t<int64_t> extracted_counts(instances);
    py::array_t<uint64_t> selected_lo(std::vector<py::ssize_t>{instances, n_customers});
    py::array_t<uint64_t> selected_hi(std::vector<py::ssize_t>{instances, n_customers});
    py::array_t<uint64_t> selected_words(
        std::vector<py::ssize_t>{instances, n_customers, MAX_MASK_WORDS});
    py::array_t<int64_t> best_permutations(std::vector<py::ssize_t>{instances, n_customers});
    py::array_t<bool> best_starts(std::vector<py::ssize_t>{instances, n_customers});
    auto permutation_out = best_permutations.mutable_unchecked<2>();
    auto starts_out = best_starts.mutable_unchecked<2>();
    auto cost_out = costs.mutable_unchecked<1>();
    auto source_out = source_costs.mutable_unchecked<1>();
    auto seconds_out = search_seconds.mutable_unchecked<1>();
    auto lp_seconds_out = lp_seconds.mutable_unchecked<1>();
    auto bound_out = bound_objectives.mutable_unchecked<1>();
    auto states_out = expanded_states.mutable_unchecked<1>();
    auto proven_out = proven_optimal.mutable_unchecked<1>();
    auto fallback_out = lp_fallback.mutable_unchecked<1>();
    auto unique_out = unique_counts.mutable_unchecked<1>();
    auto extracted_out = extracted_counts.mutable_unchecked<1>();
    auto count_out = selected_counts.mutable_unchecked<1>();
    auto lo_out = selected_lo.mutable_unchecked<2>();
    auto hi_out = selected_hi.mutable_unchecked<2>();
    auto words_out = selected_words.mutable_unchecked<3>();
    for (int64_t instance = 0; instance < instances; ++instance) {
        const FusedResult &result = results[static_cast<size_t>(instance)];
        if (!std::isfinite(result.pool.source_cost) || result.pool.routes.empty())
            throw std::runtime_error("fused route extraction found an invalid candidate");
        cost_out(instance) = result.exact.cost;
        source_out(instance) = result.pool.source_cost;
        seconds_out(instance) = result.exact.seconds;
        lp_seconds_out(instance) = result.prices.seconds;
        bound_out(instance) = result.prices.objective;
        states_out(instance) = result.exact.expanded_states;
        proven_out(instance) = result.exact.proven_optimal;
        fallback_out(instance) = result.prices.fallback;
        unique_out(instance) = static_cast<int32_t>(result.pool.routes.size());
        extracted_out(instance) = static_cast<int64_t>(result.pool.extracted_routes);
        count_out(instance) = static_cast<int32_t>(result.exact.selected_masks.size());
        for (int64_t slot = 0; slot < n_customers; ++slot) {
            lo_out(instance, slot) = 0;
            hi_out(instance, slot) = 0;
            for (int word = 0; word < MAX_MASK_WORDS; ++word)
                words_out(instance, slot, word) = 0;
        }
        std::unordered_map<Mask128, const Route *, MaskHash> route_by_mask;
        for (const Route &route : result.pool.routes) route_by_mask.emplace(route.mask, &route);
        int64_t position = 0;
        for (size_t slot = 0; slot < result.exact.selected_masks.size(); ++slot) {
            const Mask128 &mask = result.exact.selected_masks[slot];
            const Route &route = *route_by_mask.at(mask);
            for (int64_t j = route.begin; j < route.end; ++j, ++position) {
                permutation_out(instance, position) = permutation_ptr[route.source * n_customers + j];
                starts_out(instance, position) = j == route.begin;
            }
            lo_out(instance, static_cast<int64_t>(slot)) = mask.lo;
            hi_out(instance, static_cast<int64_t>(slot)) = mask.hi;
            for (int word = 0; word < MAX_MASK_WORDS; ++word)
                words_out(instance, static_cast<int64_t>(slot), word)
                    = mask_word(mask, word);
        }
    }
    py::dict output;
    output["permutations"] = std::move(best_permutations);
    output["route_starts"] = std::move(best_starts);
    output["costs"] = std::move(costs);
    output["source_costs"] = std::move(source_costs);
    output["search_seconds"] = std::move(search_seconds);
    output["lp_seconds"] = std::move(lp_seconds);
    output["bound_objectives"] = std::move(bound_objectives);
    output["expanded_states"] = std::move(expanded_states);
    output["proven_optimal"] = std::move(proven_optimal);
    output["lp_fallback"] = std::move(lp_fallback);
    output["unique_counts"] = std::move(unique_counts);
    output["extracted_counts"] = std::move(extracted_counts);
    output["selected_counts"] = std::move(selected_counts);
    output["selected_lo"] = std::move(selected_lo);
    output["selected_hi"] = std::move(selected_hi);
    output["selected_words"] = std::move(selected_words);
    output["total_seconds"] = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - total_started).count();
    output["bound_method"] = bound_method;
    output["route_cost_source"] = use_route_costs ? "precomputed" : "coordinates";
    output["is_open"] = is_open;
#ifdef ROUTE_POOL_WITH_HIGHS
    output["highs_available"] = true;
#else
    output["highs_available"] = false;
#endif
    return output;
}

PYBIND11_MODULE(_basin_dfs, module) {
    module.doc() = "Fused route pool, HiGHS bound and OpenMP DFS (1..1024 customers)";
    module.def("solve_route_pools_fused", &solve_route_pools_fused_native,
        py::arg("permutations"), py::arg("route_starts"), py::arg("coordinates"),
        py::arg("candidate_order"), py::arg("pool_size"), py::arg("augmentations"),
        py::arg("num_threads") = 16, py::arg("time_limit") = 10.0,
        py::arg("node_limit") = 0, py::arg("bound_method") = "lp",
        py::arg("is_open") = false, py::arg("max_unique_routes") = 3200);
}
