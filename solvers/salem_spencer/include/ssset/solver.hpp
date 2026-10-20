#pragma once

#include <vector>
#include <functional>
#include <atomic>
#include <mutex>
#include <string>
#include <memory>
#include "bitset.hpp"
#include "constraints.hpp"

namespace ssset {

enum class SolverMode {
    ENUMERATE,
    COUNT,
    ONE
};

enum class OutputFormat {
    TEXT,
    JSONL,
    BINARY
};

struct SolverConfig {
    int n = 0;
    SolverMode mode = SolverMode::ONE;
    OutputFormat format = OutputFormat::TEXT;
    int threads = 1;
    bool verify = false;
    bool deterministic = true;
    uint64_t limit = 0;
    bool quiet = false;
    bool use_symmetry = true;
    bool store_solutions = true;
};

struct SolverStats {
    std::atomic<uint64_t> nodes_explored{0};
    std::atomic<uint64_t> solutions_found{0};
    std::atomic<uint64_t> pruned_by_bound{0};
    std::atomic<uint64_t> pruned_by_constraint{0};
    double time_seconds{0.0};
    int optimal_size{0};
    bool optimality_proven{false};
    bool enumeration_complete{false};
    bool limit_reached{false};
};

struct ThreadStats {
    uint64_t nodes_explored = 0;
    uint64_t solutions_found = 0;
    uint64_t pruned_by_bound = 0;
};

template<typename Bitset>
struct SearchState {
    Bitset chosen;
    Bitset candidates;
    Bitset forbidden;
    int current_size = 0;
    int var_idx = 0;
};

using SolutionCallback = std::function<void(const std::vector<int>&)>;

class ISolver {
public:
    virtual ~ISolver() = default;
    virtual void solve() = 0;
    virtual const std::vector<std::vector<int>>& get_solutions() const = 0;
    virtual const SolverStats& get_stats() const = 0;
    virtual int get_optimal_size() const = 0;
    virtual void set_callback(SolutionCallback cb) = 0;
    virtual void cancel() = 0;
    virtual bool is_cancelled() const = 0;
};

template<typename Bitset>
class Solver : public ISolver {
public:
    explicit Solver(const SolverConfig& config);
    ~Solver() override;

    void solve() override;

    const std::vector<std::vector<int>>& get_solutions() const override { return solutions_; }
    const SolverStats& get_stats() const override { return stats_; }
    int get_optimal_size() const override { return stats_.optimal_size; }

    void set_callback(SolutionCallback cb) override { callback_ = std::move(cb); }

    void cancel() override { cancelled_.store(true); }
    bool is_cancelled() const override { return cancelled_.load(); }

private:
    SolverConfig config_;
    ConstraintData constraints_;
    SolverStats stats_;
    std::vector<std::vector<int>> solutions_;
    SolutionCallback callback_;
    std::atomic<bool> cancelled_{false};
    uint64_t emitted_{0};
    std::mutex solutions_mutex_;

    std::vector<int> var_order_;

    std::atomic<int> global_best_size_{0};
    Bitset best_solution_bits_;
    std::atomic<bool> best_solution_valid_{false};
    std::mutex best_solution_mutex_;

    int greedy_lower_bound();
    void store_best_solution(const Bitset& chosen);

    void build_frontier(std::vector<SearchState<Bitset>>& tasks, int min_tasks, int bound, bool is_max_phase);

    int find_optimal_size();
    int parallel_find_optimal_size();

    void enumerate_solutions(int target_size);

    int dfs_max(Bitset& chosen, Bitset& candidates, Bitset& forbidden,
                int current_size, int var_idx, int best_so_far, ThreadStats& local_stats);

    void dfs_enum(Bitset& chosen, Bitset& candidates, Bitset& forbidden,
                  int current_size, int target_size, int var_idx, ThreadStats& local_stats);

    void parallel_enumerate(int target_size);

    bool is_canonical(const Bitset& chosen) const;
    void init_var_order();
    
    Bitset make_bitset() const;
    Bitset make_full_candidates() const;
};

std::unique_ptr<ISolver> create_solver(const SolverConfig& config);

std::vector<std::vector<int>> solve_ssset(int n, SolverMode mode = SolverMode::ENUMERATE, int threads = 1);

}
