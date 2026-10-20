#pragma once

#include <vector>
#include <cstdint>
#include <type_traits>
#include "bitset.hpp"

namespace ssset {

struct APTriple {
    int a, b, c;
};

class ConstraintData {
public:
    int n_;
    std::vector<APTriple> all_triples_;
    std::vector<std::vector<int>> triples_by_element_;
    std::vector<int> ap_count_;

    ConstraintData() : n_(0) {}
    
    void init(int n) {
        n_ = n;
        all_triples_.clear();
        triples_by_element_.assign(n + 1, {});
        ap_count_.assign(n + 1, 0);
        
        for (int b = 2; b < n; ++b) {
            for (int d = 1; b - d >= 1 && b + d <= n; ++d) {
                int a = b - d;
                int c = b + d;
                
                int idx = static_cast<int>(all_triples_.size());
                all_triples_.push_back({a, b, c});
                
                triples_by_element_[a].push_back(idx);
                triples_by_element_[b].push_back(idx);
                triples_by_element_[c].push_back(idx);
                
                ap_count_[a]++;
                ap_count_[b]++;
                ap_count_[c]++;
            }
        }
    }
    
    template<typename Bitset>
    void update_forbidden_incremental(int x, const Bitset& chosen, Bitset& forbidden) const {
        chosen.for_each_set([&](int e) {
            if (e == x) return;
            
            int sum = x + e;
            if ((sum & 1) == 0) {
                int m = sum >> 1;
                if (m >= 1 && m <= n_) {
                    forbidden.set(m - 1);
                }
            }
            
            int v1 = 2 * e - x;
            if (v1 >= 1 && v1 <= n_) {
                forbidden.set(v1 - 1);
            }
            
            int v2 = 2 * x - e;
            if (v2 >= 1 && v2 <= n_) {
                forbidden.set(v2 - 1);
            }
        });
    }
    
    template<typename Bitset>
    int compute_packing_bound(const Bitset& allowed) const {
        Bitset used;
        if constexpr (std::is_same_v<Bitset, DynamicBitset>) {
            used.resize(n_);
        }
        int packed = 0;
        
        for (const auto& t : all_triples_) {
            if (allowed.test(t.a - 1) && allowed.test(t.b - 1) && allowed.test(t.c - 1)) {
                if (!used.test(t.a - 1) && !used.test(t.b - 1) && !used.test(t.c - 1)) {
                    used.set(t.a - 1);
                    used.set(t.b - 1);
                    used.set(t.c - 1);
                    packed++;
                }
            }
        }
        
        return static_cast<int>(allowed.count()) - packed;
    }
    
    size_t num_triples() const { return all_triples_.size(); }
    int get_ap_count(int elem) const { return ap_count_[elem]; }
};

}
