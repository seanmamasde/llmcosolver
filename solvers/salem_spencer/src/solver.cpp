#include "ssset/solver.hpp"
#include "ssset/verifier.hpp"

#include <algorithm>
#include <chrono>
#include <deque>
#include <iostream>
#include <thread>

namespace ssset {

template<typename Bitset>
Solver<Bitset>::Solver(const SolverConfig& config) : config_(config) {
    constraints_.init(config_.n);
    init_var_order();
    best_solution_bits_ = make_bitset();
}

template<typename Bitset>
Solver<Bitset>::~Solver() = default;

template<typename Bitset>
Bitset Solver<Bitset>::make_bitset() const {
    if constexpr (std::is_same_v<Bitset, DynamicBitset>) {
        return DynamicBitset(config_.n);
    } else {
        return Bitset{};
    }
}

template<typename Bitset>
Bitset Solver<Bitset>::make_full_candidates() const {
    Bitset candidates = make_bitset();
    for (int i = 1; i <= config_.n; ++i) {
        candidates.set(i - 1);
    }
    return candidates;
}

template<typename Bitset>
void Solver<Bitset>::init_var_order() {
    var_order_.resize(config_.n);
    for (int i = 0; i < config_.n; ++i) {
        var_order_[i] = i + 1;
    }

    if (config_.mode == SolverMode::ONE) {
        std::sort(var_order_.begin(), var_order_.end(), [this](int a, int b) {
            return constraints_.get_ap_count(a) > constraints_.get_ap_count(b);
        });
    }
}

template<typename Bitset>
int Solver<Bitset>::greedy_lower_bound() {
    Bitset chosen = make_bitset();
    Bitset forbidden = make_bitset();
    int size = 0;

    for (int v : var_order_) {
        if (!forbidden.test(v - 1)) {
            chosen.set(v - 1);
            constraints_.update_forbidden_incremental(v, chosen, forbidden);
            size++;
        }
    }

    store_best_solution(chosen);
    return size;
}

template<typename Bitset>
void Solver<Bitset>::store_best_solution(const Bitset& chosen) {
    std::lock_guard<std::mutex> lock(best_solution_mutex_);
    if (best_solution_valid_.load() && chosen.count() <= best_solution_bits_.count()) return;
    best_solution_bits_ = chosen;
    best_solution_valid_ = true;
}

template<typename Bitset>
void Solver<Bitset>::build_frontier(std::vector<SearchState<Bitset>>& tasks, int min_tasks, int bound, bool is_max_phase) {
    tasks.clear();

    SearchState<Bitset> root;
    root.chosen = make_bitset();
    root.candidates = make_full_candidates();
    root.forbidden = make_bitset();

    std::deque<SearchState<Bitset>> q;
    q.push_back(root);

    const int max_var_idx = is_max_phase ? 24 : 32;
    const int min_remaining_to_split = is_max_phase ? 14 : 18;

    auto passes_bound = [&](const SearchState<Bitset>& s) {
        Bitset allowed = s.candidates & ~s.forbidden & ~s.chosen;
        int remaining = static_cast<int>(allowed.count());
        if (is_max_phase) {
            return s.current_size + remaining > bound;
        }
        return s.current_size + remaining >= bound;
    };

    while (!cancelled_.load() && !q.empty() && static_cast<int>(q.size() + tasks.size()) < min_tasks) {
        SearchState<Bitset> state = q.front();
        q.pop_front();

        if (!passes_bound(state)) {
            continue;
        }

        Bitset allowed = state.candidates & ~state.forbidden & ~state.chosen;
        int remaining = static_cast<int>(allowed.count());

        if (state.var_idx >= max_var_idx || remaining <= min_remaining_to_split) {
            tasks.push_back(std::move(state));
            continue;
        }

        int best_var = -1;
        int next_var_idx = state.var_idx;
        for (int i = state.var_idx; i < config_.n; ++i) {
            int v = var_order_[i];
            if (allowed.test(v - 1)) {
                best_var = v;
                next_var_idx = i;
                break;
            }
        }

        if (best_var == -1) {
            tasks.push_back(std::move(state));
            continue;
        }

        SearchState<Bitset> include_state = state;
        include_state.chosen.set(best_var - 1);
        constraints_.update_forbidden_incremental(best_var, include_state.chosen, include_state.forbidden);
        include_state.current_size++;
        include_state.var_idx = next_var_idx + 1;

        SearchState<Bitset> exclude_state = state;
        exclude_state.candidates.reset(best_var - 1);
        exclude_state.var_idx = next_var_idx + 1;

        if (passes_bound(include_state)) {
            q.push_back(std::move(include_state));
        }
        if (passes_bound(exclude_state)) {
            q.push_back(std::move(exclude_state));
        }

        if (q.empty()) {
            break;
        }
    }

    while (!q.empty()) {
        tasks.push_back(std::move(q.front()));
        q.pop_front();
    }

    if (tasks.empty()) {
        tasks.push_back(root);
    }
}

template<typename Bitset>
void Solver<Bitset>::solve() {
    auto start = std::chrono::high_resolution_clock::now();

    best_solution_valid_ = false;
    emitted_ = 0;
    solutions_.clear();
    stats_.optimality_proven = false;
    stats_.enumeration_complete = false;
    stats_.limit_reached = false;

    int target_size = (config_.threads > 1) ? parallel_find_optimal_size() : find_optimal_size();
    stats_.optimal_size = target_size;
    stats_.optimality_proven = !cancelled_.load();

    if (!config_.quiet) {
        std::cerr << "Optimal size: " << target_size << std::endl;
    }

    if (config_.mode == SolverMode::ONE || !stats_.optimality_proven) {
        if (best_solution_valid_) {
            std::lock_guard<std::mutex> lock(solutions_mutex_);
            solutions_.clear();
            if (config_.mode != SolverMode::COUNT) {
                solutions_.push_back(best_solution_bits_.to_vector());
                stats_.solutions_found.store(1);
            } else {
                stats_.solutions_found.store(0);
            }
        }
        auto end = std::chrono::high_resolution_clock::now();
        stats_.time_seconds = std::chrono::duration<double>(end - start).count();
        return;
    }

    {
        std::lock_guard<std::mutex> lock(solutions_mutex_);
        solutions_.clear();
    }

    stats_.solutions_found.store(0, std::memory_order_relaxed);
    stats_.nodes_explored.store(0, std::memory_order_relaxed);
    stats_.pruned_by_bound.store(0, std::memory_order_relaxed);

    if (config_.threads > 1) {
        parallel_enumerate(target_size);
    } else {
        enumerate_solutions(target_size);
    }
    stats_.enumeration_complete = !cancelled_.load();

    auto end = std::chrono::high_resolution_clock::now();
    stats_.time_seconds = std::chrono::duration<double>(end - start).count();
}

template<typename Bitset>
int Solver<Bitset>::find_optimal_size() {
    int best0 = greedy_lower_bound();
    global_best_size_.store(best0, std::memory_order_relaxed);

    Bitset chosen = make_bitset();
    Bitset candidates = make_full_candidates();
    Bitset forbidden = make_bitset();

    ThreadStats local_stats;
    int best = dfs_max(chosen, candidates, forbidden, 0, 0, best0, local_stats);

    stats_.nodes_explored.store(local_stats.nodes_explored, std::memory_order_relaxed);
    stats_.pruned_by_bound.store(local_stats.pruned_by_bound, std::memory_order_relaxed);

    return best;
}

template<typename Bitset>
int Solver<Bitset>::parallel_find_optimal_size() {
    int best0 = greedy_lower_bound();
    global_best_size_.store(best0, std::memory_order_relaxed);

    std::vector<SearchState<Bitset>> tasks;
    build_frontier(tasks, std::max(config_.threads * 2048, 8192), best0, true);

    std::atomic<size_t> task_idx{0};
    std::vector<std::thread> threads;
    std::vector<ThreadStats> results(config_.threads);

    auto worker = [&](int tid) {
        ThreadStats local_stats;

        while (true) {
            size_t idx = task_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= tasks.size()) break;
            if (cancelled_.load(std::memory_order_relaxed)) break;

            SearchState<Bitset> state = tasks[idx];
            int snapshot = global_best_size_.load(std::memory_order_relaxed);
            (void)dfs_max(state.chosen, state.candidates, state.forbidden, state.current_size, state.var_idx, snapshot, local_stats);
        }

        results[tid] = local_stats;
    };

    for (int t = 0; t < config_.threads; ++t) {
        threads.emplace_back(worker, t);
    }

    for (auto& t : threads) {
        t.join();
    }

    uint64_t nodes = 0;
    uint64_t pruned = 0;
    for (const auto& r : results) {
        nodes += r.nodes_explored;
        pruned += r.pruned_by_bound;
    }

    stats_.nodes_explored.store(nodes, std::memory_order_relaxed);
    stats_.pruned_by_bound.store(pruned, std::memory_order_relaxed);

    return global_best_size_.load(std::memory_order_relaxed);
}

template<typename Bitset>
int Solver<Bitset>::dfs_max(Bitset& chosen, Bitset& candidates, Bitset& forbidden, int current_size, int var_idx,
                    int best_so_far, ThreadStats& local_stats) {
    if (cancelled_.load(std::memory_order_relaxed)) {
        return best_so_far;
    }

    int global_best = global_best_size_.load(std::memory_order_relaxed);
    if (global_best > best_so_far) {
        best_so_far = global_best;
    }

    local_stats.nodes_explored++;

    Bitset allowed = candidates & ~forbidden & ~chosen;
    int remaining = static_cast<int>(allowed.count());

    if (remaining == 0) {
        if (current_size > best_so_far) {
            int expected = global_best_size_.load(std::memory_order_relaxed);
            while (current_size > expected &&
                   !global_best_size_.compare_exchange_weak(expected, current_size, std::memory_order_relaxed)) {
            }
            store_best_solution(chosen);
            return current_size;
        }
        if (config_.mode == SolverMode::ONE && !best_solution_valid_ && current_size == best_so_far) {
            store_best_solution(chosen);
        }
        return best_so_far;
    }

    if (current_size + remaining <= best_so_far) {
        local_stats.pruned_by_bound++;
        return best_so_far;
    }

    if (remaining > 20 && var_idx < 15) {
        int tighter = constraints_.compute_packing_bound(allowed);
        if (current_size + tighter <= best_so_far) {
            local_stats.pruned_by_bound++;
            return best_so_far;
        }
    }

    int best_var = -1;
    for (int i = var_idx; i < config_.n; ++i) {
        int v = var_order_[i];
        if (allowed.test(v - 1)) {
            best_var = v;
            var_idx = i;
            break;
        }
    }

    if (best_var == -1) {
        allowed.for_each_set([&](int v) {
            if (best_var == -1) {
                best_var = v;
            }
        });
        if (best_var == -1) {
            return best_so_far;
        }
    }

    int result = best_so_far;

    Bitset include_forbidden = forbidden;
    Bitset include_chosen = chosen;
    include_chosen.set(best_var - 1);
    constraints_.update_forbidden_incremental(best_var, include_chosen, include_forbidden);

    result = dfs_max(include_chosen, candidates, include_forbidden, current_size + 1, var_idx + 1, result, local_stats);

    Bitset exclude_candidates = candidates;
    exclude_candidates.reset(best_var - 1);
    result = dfs_max(chosen, exclude_candidates, forbidden, current_size, var_idx + 1, result, local_stats);

    return result;
}

template<typename Bitset>
void Solver<Bitset>::enumerate_solutions(int target_size) {
    Bitset chosen = make_bitset();
    Bitset candidates = make_full_candidates();
    Bitset forbidden = make_bitset();

    ThreadStats local_stats;
    dfs_enum(chosen, candidates, forbidden, 0, target_size, 0, local_stats);

    stats_.nodes_explored.store(local_stats.nodes_explored, std::memory_order_relaxed);
    stats_.pruned_by_bound.store(local_stats.pruned_by_bound, std::memory_order_relaxed);
    stats_.solutions_found.store(local_stats.solutions_found, std::memory_order_relaxed);
}

template<typename Bitset>
void Solver<Bitset>::dfs_enum(Bitset& chosen, Bitset& candidates, Bitset& forbidden, int current_size, int target_size,
                     int var_idx, ThreadStats& local_stats) {
    if (cancelled_.load(std::memory_order_relaxed)) {
        return;
    }

    local_stats.nodes_explored++;

    if (current_size == target_size) {
        if (!config_.use_symmetry || is_canonical(chosen)) {
            std::lock_guard<std::mutex> lock(solutions_mutex_);
            if (config_.limit && emitted_ >= config_.limit) {
                stats_.limit_reached = true;
                cancelled_.store(true);
                return;
            }
            emitted_++;
            local_stats.solutions_found++;
            if (config_.mode != SolverMode::COUNT) {
                std::vector<int> solution = chosen.to_vector();
                if (callback_) {
                    callback_(solution);
                }
                if (config_.store_solutions) solutions_.push_back(std::move(solution));
            }
            if (config_.limit && emitted_ >= config_.limit) {
                stats_.limit_reached = true;
                cancelled_.store(true);
            }
        }
        return;
    }

    Bitset allowed = candidates & ~forbidden & ~chosen;
    int remaining = static_cast<int>(allowed.count());

    if (remaining == 0) {
        return;
    }

    if (current_size + remaining < target_size) {
        local_stats.pruned_by_bound++;
        return;
    }

    int best_var = -1;
    for (int i = var_idx; i < config_.n; ++i) {
        int v = var_order_[i];
        if (allowed.test(v - 1)) {
            best_var = v;
            var_idx = i;
            break;
        }
    }

    if (best_var == -1) {
        allowed.for_each_set([&](int v) {
            if (best_var == -1) {
                best_var = v;
            }
        });
        if (best_var == -1) {
            return;
        }
    }

    Bitset include_forbidden = forbidden;
    Bitset include_chosen = chosen;
    include_chosen.set(best_var - 1);
    constraints_.update_forbidden_incremental(best_var, include_chosen, include_forbidden);

    dfs_enum(include_chosen, candidates, include_forbidden, current_size + 1, target_size, var_idx + 1, local_stats);

    Bitset exclude_candidates = candidates;
    exclude_candidates.reset(best_var - 1);
    dfs_enum(chosen, exclude_candidates, forbidden, current_size, target_size, var_idx + 1, local_stats);
}

template<typename Bitset>
void Solver<Bitset>::parallel_enumerate(int target_size) {
    std::vector<SearchState<Bitset>> tasks;
    build_frontier(tasks, std::max(config_.threads * 2048, 8192), target_size, false);

    std::atomic<size_t> task_idx{0};
    std::vector<std::thread> threads;
    std::vector<ThreadStats> results(config_.threads);

    auto worker = [&](int tid) {
        ThreadStats local_stats;

        while (true) {
            size_t idx = task_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= tasks.size()) break;
            if (cancelled_.load(std::memory_order_relaxed)) break;

            SearchState<Bitset> state = tasks[idx];
            dfs_enum(state.chosen, state.candidates, state.forbidden, state.current_size, target_size, state.var_idx, local_stats);
        }

        results[tid] = local_stats;
    };

    for (int t = 0; t < config_.threads; ++t) {
        threads.emplace_back(worker, t);
    }

    for (auto& t : threads) {
        t.join();
    }

    uint64_t nodes = 0;
    uint64_t pruned = 0;
    uint64_t solutions = 0;

    for (const auto& r : results) {
        nodes += r.nodes_explored;
        pruned += r.pruned_by_bound;
        solutions += r.solutions_found;
    }

    stats_.nodes_explored.store(nodes, std::memory_order_relaxed);
    stats_.pruned_by_bound.store(pruned, std::memory_order_relaxed);
    stats_.solutions_found.store(solutions, std::memory_order_relaxed);
}

template<typename Bitset>
bool Solver<Bitset>::is_canonical(const Bitset& chosen) const {
    Bitset reflected = make_bitset();
    int n = config_.n;

    chosen.for_each_set([&](int v) {
        reflected.set(n - v);
    });

    return !(reflected < chosen);
}

template class Solver<Bitset256>;
template class Solver<DynamicBitset>;

std::unique_ptr<ISolver> create_solver(const SolverConfig& config) {
    if (config.n <= 256) {
        return std::make_unique<Solver<Bitset256>>(config);
    } else {
        return std::make_unique<Solver<DynamicBitset>>(config);
    }
}

std::vector<std::vector<int>> solve_ssset(int n, SolverMode mode, int threads) {
    SolverConfig config;
    config.n = n;
    config.mode = mode;
    config.threads = threads;

    auto solver = create_solver(config);
    solver->solve();

    return solver->get_solutions();
}

}
