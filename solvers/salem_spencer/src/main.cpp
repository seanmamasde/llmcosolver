#include "ssset/solver.hpp"
#include "ssset/verifier.hpp"
#include "ssset/sz_table.hpp"
#include <chrono>
#include <csignal>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
volatile std::sig_atomic_t interrupted = 0;
void on_signal(int) { interrupted = 1; }
long long integer(const std::string& text) {
    size_t end = 0;
    auto result = std::stoll(text, &end);
    if (end != text.size()) throw std::invalid_argument("expected an integer");
    return result;
}
}

int main(int argc, char** argv) {
    try {
        ssset::SolverConfig config;
        config.mode = ssset::SolverMode::ENUMERATE;
        config.format = ssset::OutputFormat::JSONL;
        config.use_symmetry = false;
        config.store_solutions = false;
        config.quiet = true;
        double seconds = 0;
        bool check_table = false;
        for (int i = 1; i < argc; ++i) {
            std::string flag = argv[i];
            auto value = [&]() -> std::string {
                if (++i >= argc) throw std::invalid_argument("missing option value");
                return argv[i];
            };
            if (flag == "--help") {
                std::cout << "solver --n N [--mode enumerate|count|one] [--threads T]\n"
                          << "       [--limit L] [--seconds S] [--symmetry none|reflection]\n"
                          << "       [--verify] [--check-table] [--format jsonl|text] [--quiet]\n";
                return 0;
            } else if (flag == "--n") {
                auto number = integer(value());
                if (number < 1 || number > 100000) throw std::invalid_argument("invalid n");
                config.n = static_cast<int>(number);
            } else if (flag == "--threads") {
                auto number = integer(value());
                if (number < 1 || number > 1024) throw std::invalid_argument("invalid threads");
                config.threads = static_cast<int>(number);
            }
            else if (flag == "--limit") {
                auto number = integer(value());
                if (number < 0) throw std::invalid_argument("limit must be nonnegative");
                config.limit = number;
            } else if (flag == "--seconds") {
                auto text = value();
                size_t end = 0;
                seconds = std::stod(text, &end);
                if (end != text.size()) throw std::invalid_argument("invalid seconds");
                if (!(seconds >= 0 && seconds < 1e12)) throw std::invalid_argument("invalid seconds");
            } else if (flag == "--mode") {
                auto mode = value();
                if (mode == "enumerate") config.mode = ssset::SolverMode::ENUMERATE;
                else if (mode == "count") config.mode = ssset::SolverMode::COUNT;
                else if (mode == "one") config.mode = ssset::SolverMode::ONE;
                else throw std::invalid_argument("invalid mode");
            } else if (flag == "--format") {
                auto format = value();
                if (format == "jsonl") config.format = ssset::OutputFormat::JSONL;
                else if (format == "text") config.format = ssset::OutputFormat::TEXT;
                else throw std::invalid_argument("format must be jsonl or text");
            } else if (flag == "--symmetry") {
                auto symmetry = value();
                if (symmetry != "none" && symmetry != "reflection") throw std::invalid_argument("invalid symmetry");
                config.use_symmetry = symmetry == "reflection";
            } else if (flag == "--no-symmetry") config.use_symmetry = false;
            else if (flag == "--verify") config.verify = true;
            else if (flag == "--check-table") check_table = true;
            else if (flag == "--quiet") config.quiet = true;
            else throw std::invalid_argument("unknown option: " + flag);
        }
        if (config.n < 1 || config.n > 100000 || config.threads < 1 || config.threads > 1024)
            throw std::invalid_argument("n/threads outside supported range");
        bool json = config.format == ssset::OutputFormat::JSONL;
        if (json) std::cout << "{\"record\":\"instance\",\"schema\":\"extremal.witness.v1\","
            << "\"problem\":\"salem_spencer\",\"parameters\":{\"n\":" << config.n
            << "},\"search_scope\":\"global\",\"equivalence\":\""
            << (config.use_symmetry ? "reflection" : "labelled_integer_sets") << "\"}\n" << std::flush;
        auto solver = ssset::create_solver(config);
        std::atomic<bool> failed{false}, finished{false}, timed_out{false};
        auto emit = [&](const std::vector<int>& solution, bool optimal) {
            if (config.verify && !ssset::verify_solution(solution, config.n, solution.size()).valid) {
                failed.store(true);
                solver->cancel();
                return;
            }
            if (json) std::cout << "{\"record\":\"witness\",\"objective\":" << solution.size()
                << ",\"global_status\":\"" << (optimal ? "globally_optimal" : "verified_lower_bound")
                << "\",\"solution\":[";
            for (size_t i = 0; i < solution.size(); ++i) {
                if (i) std::cout << (json ? "," : " ");
                std::cout << solution[i];
            }
            std::cout << (json ? "]}\n" : "\n") << std::flush;
        };
        solver->set_callback([&](const auto& solution) { emit(solution, true); });
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        auto start = std::chrono::steady_clock::now();
        std::thread timer([&]() {
            while (!finished.load()) {
                double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                if (interrupted || (seconds > 0 && elapsed >= seconds)) {
                    timed_out.store(!interrupted);
                    solver->cancel();
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        });
        try { solver->solve(); }
        catch (...) { finished.store(true); timer.join(); throw; }
        finished.store(true);
        timer.join();
        const auto& stats = solver->get_stats();
        if (config.mode == ssset::SolverMode::ONE || !stats.optimality_proven) {
            for (const auto& solution : solver->get_solutions()) emit(solution, stats.optimality_proven);
        }
        if (check_table && stats.optimality_proven && ssset::get_known_sz(config.n) >= 0
            && stats.optimal_size != ssset::get_known_sz(config.n)) failed.store(true);
        std::string reason = failed.load() ? "verification_failed" : stats.limit_reached ? "solution_limit"
            : interrupted ? "interrupted" : timed_out.load() ? "time_limit" : "exhausted";
        if (json) {
            std::cout << std::boolalpha << "{\"record\":\"summary\",\"best_size\":" << stats.optimal_size
                << ",\"optimal_size\":" << (stats.optimality_proven ? std::to_string(stats.optimal_size) : "null")
                << ",\"optimality_proven\":" << (stats.optimality_proven && !failed.load())
                << ",\"enumeration_complete\":" << (stats.enumeration_complete && !failed.load())
                << ",\"witness_count\":" << stats.solutions_found.load()
                << ",\"nodes\":" << stats.nodes_explored.load()
                << ",\"seconds\":" << stats.time_seconds << ",\"stop_reason\":\"" << reason << "\"}\n";
        } else std::cerr << "best_size=" << stats.optimal_size << " witnesses=" << stats.solutions_found.load()
                       << " complete=" << stats.enumeration_complete << " stop=" << reason << '\n';
        return failed.load() ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
