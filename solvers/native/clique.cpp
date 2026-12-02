// Deterministic bitset/color-bound search with a persistent iterative DFS stack.
// Independent shards partition cliques by their largest vertex, modulo shards.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

namespace fs = std::filesystem;
using Bits = std::vector<uint64_t>;
using Clock = std::chrono::steady_clock;
static volatile std::sig_atomic_t stopping = 0;
static void stop_signal(int) { stopping = 1; }

template<class T> void put(std::ostream& s, const T& x) {
    s.write(reinterpret_cast<const char*>(&x), sizeof(x));
}
template<class T> T get(std::istream& s) {
    T x; s.read(reinterpret_cast<char*>(&x), sizeof(x)); return x;
}
template<class T> void put_vector(std::ostream& s, const std::vector<T>& x) {
    put<uint64_t>(s, x.size());
    s.write(reinterpret_cast<const char*>(x.data()), x.size()*sizeof(T));
}
template<class T> std::vector<T> get_vector(std::istream& s, uint64_t limit) {
    auto size = get<uint64_t>(s);
    if (size > limit) throw std::runtime_error("invalid checkpoint vector length");
    std::vector<T> x(size);
    s.read(reinterpret_cast<char*>(x.data()), size*sizeof(T)); return x;
}
static void sync_file(const fs::path& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0 || fsync(fd)) { if (fd >= 0) close(fd); throw std::runtime_error("fsync failed"); }
    close(fd);
}
static bool any(const Bits& bits) {
    for (auto word : bits) if (word) return true;
    return false;
}
static int first(const Bits& bits) {
    for (size_t i = 0; i < bits.size(); ++i)
        if (bits[i]) return int(64*i + __builtin_ctzll(bits[i]));
    return -1;
}
static void erase(Bits& bits, int v) { bits[v/64] &= ~(uint64_t(1) << (v%64)); }
struct Frame {
    Bits candidates;
    std::vector<int32_t> selected, order, bounds;
    int32_t index = -1;
};

struct Search {
    uint32_t n = 0, words = 0;
    int32_t target = 0, shard = 0, shards = 1, root = -1;
    bool maximum = false;
    Bits graph;
    std::vector<int32_t> best;
    std::vector<Frame> stack;
    uint64_t nodes = 0, emitted = 0, output_offset = 0;
    double previous_seconds = 0;
    fs::path out;
    std::ofstream output;
    Clock::time_point started = Clock::now();

    bool edge(int i, int j) const { return (graph[i*words+j/64] >> (j%64)) & 1; }
    Bits intersect(const Bits& a, int v) const {
        Bits result(words);
        for (uint32_t i = 0; i < words; ++i) result[i] = a[i] & graph[v*words+i];
        return result;
    }
    Frame frame(std::vector<int32_t> selected, Bits candidates) const {
        Frame f;
        f.selected = std::move(selected); f.candidates = candidates;
        int color = 0;
        while (any(candidates)) {
            ++color;
            Bits available = candidates;
            while (any(available)) {
                int v = first(available);
                erase(candidates, v); erase(available, v);
                for (uint32_t i = 0; i < words; ++i) available[i] &= ~graph[v*words+i];
                f.order.push_back(v); f.bounds.push_back(color);
            }
        }
        f.index = int32_t(f.order.size()) - 1;
        return f;
    }
    void emit(std::vector<int32_t> ids) {
        std::sort(ids.begin(), ids.end());
        output << "{\"record\":\"" << (maximum ? "incumbent" : "clique") << "\",\"ids\":[";
        for (size_t i = 0; i < ids.size(); ++i) output << (i ? "," : "") << ids[i];
        output << "]}\n";
        ++emitted;
    }
    void consider(const std::vector<int32_t>& ids) {
        if (maximum && ids.size() > best.size()) { best = ids; emit(ids); }
    }
    bool complete() const { return root < 0 && stack.empty(); }
    double elapsed() const { return std::chrono::duration<double>(Clock::now()-started).count(); }
    void status(const std::string& reason) {
        auto temp = out / "status.json.tmp";
        std::ofstream s(temp); s.exceptions(std::ios::badbit | std::ios::failbit);
        s << "{\"mode\":\"" << (maximum ? "maximum" : "target")
          << "\",\"target\":" << target << ",\"shard\":" << shard << ",\"shards\":" << shards
          << ",\"complete\":" << (complete() ? "true" : "false")
          << ",\"best_size\":" << best.size() << ",\"best_ids\":[";
        for (size_t i = 0; i < best.size(); ++i) s << (i ? "," : "") << best[i];
        s << "],\"nodes\":" << nodes << ",\"witness_count\":" << emitted
          << ",\"checkpoint_output_bytes\":" << output_offset
          << ",\"next_root\":" << root << ",\"pending_frames\":" << stack.size()
          << ",\"seconds\":" << previous_seconds + elapsed()
          << ",\"stop_reason\":\"" << reason << "\"}\n";
        s.close(); fs::rename(temp, out / "status.json");
    }
    void checkpoint(const std::string& reason) {
        output.flush(); sync_file(out / "cliques.jsonl");
        output_offset = uint64_t(output.tellp());
        auto temp = out / "checkpoint.bin.tmp";
        std::ofstream s(temp, std::ios::binary);
        s.exceptions(std::ios::badbit | std::ios::failbit);
        put<uint64_t>(s, 0x314b43494c43584cULL); // checkpoint format v1
        put(s, n); put_vector(s, graph); // exact input identity, no probabilistic hash
        put<uint8_t>(s, maximum); put(s, target); put(s, shard); put(s, shards);
        put(s, root); put(s, nodes); put(s, emitted); put(s, output_offset);
        put(s, previous_seconds + elapsed()); put_vector(s, best);
        put<uint64_t>(s, stack.size());
        for (const auto& f : stack) {
            put_vector(s, f.candidates); put_vector(s, f.selected);
            put_vector(s, f.order); put_vector(s, f.bounds); put(s, f.index);
        }
        s.close(); sync_file(temp); fs::rename(temp, out / "checkpoint.bin"); sync_file(out);
        status(reason);
    }
    void restore() {
        std::ifstream s(out / "checkpoint.bin", std::ios::binary);
        s.exceptions(std::ios::badbit | std::ios::failbit);
        if (get<uint64_t>(s) != 0x314b43494c43584cULL || get<uint32_t>(s) != n ||
            get_vector<uint64_t>(s, graph.size()) != graph)
            throw std::runtime_error("checkpoint graph differs");
        auto saved_maximum = get<uint8_t>(s);
        auto saved_target = get<int32_t>(s), saved_shard = get<int32_t>(s), saved_shards = get<int32_t>(s);
        if (saved_maximum != maximum || saved_target != target || saved_shard != shard || saved_shards != shards)
            throw std::runtime_error("checkpoint search scope differs");
        root = get<int32_t>(s); nodes = get<uint64_t>(s); emitted = get<uint64_t>(s);
        output_offset = get<uint64_t>(s); previous_seconds = get<double>(s);
        best = get_vector<int32_t>(s, n);
        auto count = get<uint64_t>(s);
        if (count > n || root >= int(n)) throw std::runtime_error("invalid checkpoint stack");
        for (uint64_t i = 0; i < count; ++i) {
            Frame f;
            f.candidates = get_vector<uint64_t>(s, words);
            f.selected = get_vector<int32_t>(s, n); f.order = get_vector<int32_t>(s, n);
            f.bounds = get_vector<int32_t>(s, n); f.index = get<int32_t>(s);
            if (f.candidates.size() != words || f.order.size() != f.bounds.size() || f.index >= int(f.order.size()))
                throw std::runtime_error("invalid checkpoint frame");
            stack.push_back(std::move(f));
        }
        auto path = out / "cliques.jsonl";
        if (!fs::exists(path) || fs::file_size(path) < output_offset)
            throw std::runtime_error("checkpoint output is missing or truncated");
        // Drop output written after the last durable checkpoint, then replay it.
        fs::resize_file(path, output_offset);
    }
    void advance() {
        ++nodes;
        if (stack.empty()) {
            while (root >= 0 && root % shards != shard) --root;
            if (root < 0) return;
            int v = root--;
            Bits p(words, 0);
            for (int j = 0; j < v; ++j) if (edge(v, j)) p[j/64] |= uint64_t(1) << (j%64);
            consider({v});
            if (!maximum && target == 1) { emit({v}); return; }
            stack.push_back(frame({v}, std::move(p)));
            return;
        }
        Frame& f = stack.back();
        const int threshold = maximum ? int(best.size()) + 1 : target;
        if (f.index < 0 || int(f.selected.size()) + f.bounds[f.index] < threshold) {
            stack.pop_back(); return;
        }
        int v = f.order[f.index--];
        auto selected = f.selected; selected.push_back(v);
        Bits p = intersect(f.candidates, v);
        erase(f.candidates, v); // parent is advanced before the child is checkpointed
        consider(selected);
        if (!maximum && int(selected.size()) == target) { emit(selected); return; }
        if (any(p)) stack.push_back(frame(std::move(selected), std::move(p)));
    }
};

int main(int argc, char** argv) try {
    std::map<std::string, std::string> args;
    bool resume = false;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--resume") resume = true;
        else if (++i < argc) args[key] = argv[i];
        else throw std::runtime_error("missing option value");
    }
    auto option = [&](const std::string& key, const std::string& fallback) {
        auto found = args.find(key); return found == args.end() ? fallback : found->second;
    };
    Search x;
    x.out = args.at("--out");
    std::string mode = option("--mode", "target");
    if (mode != "target" && mode != "maximum") throw std::runtime_error("invalid mode");
    x.maximum = mode == "maximum";
    x.target = std::stoi(option("--target", "1"));
    x.shard = std::stoi(option("--shard", "0")); x.shards = std::stoi(option("--shards", "1"));
    double seconds = std::stod(option("--seconds", "0"));
    double interval = std::stod(option("--checkpoint-seconds", "30"));
    uint64_t node_limit = std::stoull(option("--nodes", "0"));
    uint64_t output_limit = std::stoull(option("--output-bytes", "0"));
    if (x.shard < 0 || x.shards < 1 || x.shard >= x.shards || x.target < 1 ||
        !std::isfinite(seconds) || seconds < 0 || !std::isfinite(interval) || interval <= 0)
        throw std::runtime_error("invalid limits or shard");
    fs::create_directories(x.out);
    int lock = open((x.out / "owner.lock").c_str(), O_CREAT | O_RDWR, 0600);
    if (lock < 0 || flock(lock, LOCK_EX | LOCK_NB)) throw std::runtime_error("output already owned");
    std::ifstream input(args.at("--graph"), std::ios::binary);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    if (get<uint64_t>(input) != 0x31475051434c5845ULL) throw std::runtime_error("invalid graph format");
    x.n = get<uint32_t>(input);
    if (x.n < 1 || x.n > 16384) throw std::runtime_error("graph size out of range");
    x.words = (x.n+63)/64;
    x.graph.resize(x.n*x.words);
    input.read(reinterpret_cast<char*>(x.graph.data()), x.graph.size()*8);
    for (uint32_t i = 0; i < x.n; ++i) {
        if (x.edge(i, i)) throw std::runtime_error("graph has loops");
        for (uint32_t j = 0; j < i; ++j)
            if (x.edge(i, j) != x.edge(j, i)) throw std::runtime_error("graph is not undirected");
        if (x.n%64 && (x.graph[(i+1)*x.words-1] >> (x.n%64)))
            throw std::runtime_error("graph has out-of-range vertices");
    }
    if (resume) x.restore();
    else {
        if (fs::exists(x.out / "checkpoint.bin") || fs::exists(x.out / "cliques.jsonl"))
            throw std::runtime_error("existing output requires --resume");
        x.root = int32_t(x.n)-1;
        if (x.maximum && x.shards == 1) {
            // One global coloring bound is stronger than separate numeric-root
            // bounds for an unsharded maximum proof. Target enumeration remains
            // partitioned by largest vertex, including the single-shard case.
            Bits all(x.words, ~uint64_t(0));
            if (x.n%64) all.back() = (uint64_t(1) << (x.n%64))-1;
            x.root = -1;
            x.stack.push_back(x.frame({}, std::move(all)));
        }
    }
    // A stronger independently verified incumbent can tighten a resumed proof.
    // The graph, target, root partition and saved DFS stack remain unchanged.
    bool improved_warm = false;
    if (args.count("--warm")) {
        std::ifstream warm(args.at("--warm"));
        if (!warm) throw std::runtime_error("cannot read warm clique");
        std::vector<int32_t> ids;
        int32_t v;
        while (warm >> v) {
            if (v < 0 || v >= int32_t(x.n)) throw std::runtime_error("invalid warm vertex");
            for (int w : ids) if (!x.edge(v, w)) throw std::runtime_error("invalid warm clique");
            ids.push_back(v);
        }
        if (!warm.eof()) throw std::runtime_error("invalid warm file");
        if (ids.size() > x.best.size()) {
            if (resume && x.maximum && x.complete())
                throw std::runtime_error("warm clique contradicts completed maximum proof");
            x.best = std::move(ids);
            improved_warm = true;
        }
    }
    x.output.open(x.out / "cliques.jsonl", std::ios::app);
    x.output.exceptions(std::ios::badbit | std::ios::failbit);
    if (x.maximum && !x.best.empty() && (!resume || improved_warm)) x.emit(x.best);
    std::signal(SIGTERM, stop_signal); std::signal(SIGINT, stop_signal);
    x.started = Clock::now();
    const uint64_t initial_nodes = x.nodes;
    double next_checkpoint = interval;
    x.checkpoint("running");
    std::string reason = "exhausted";
    while (!x.complete()) {
        if (stopping) { reason = "signal"; break; }
        if (node_limit && x.nodes-initial_nodes >= node_limit) { reason = "node_limit"; break; }
        if (output_limit && uint64_t(x.output.tellp()) >= output_limit) { reason = "output_limit"; break; }
        if ((x.nodes & 255) == 0) {
            if (seconds && x.elapsed() >= seconds) { reason = "time_limit"; break; }
            if (x.elapsed() >= next_checkpoint) {
                x.checkpoint("running"); next_checkpoint = x.elapsed()+interval;
            }
        }
        x.advance();
    }
    x.checkpoint(reason);
    std::cout << "Finished: " << reason << ", nodes=" << x.nodes << ", witnesses=" << x.emitted << '\n';
    close(lock);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "clique_solver: " << error.what() << '\n'; return 1;
}
