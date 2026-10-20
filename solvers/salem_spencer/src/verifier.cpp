#include "ssset/verifier.hpp"
#include <algorithm>
#include <sstream>
#include <unordered_set>

namespace ssset {

VerifyResult verify_3ap_free(const std::vector<int>& set) {
    int n = static_cast<int>(set.size());
    
    std::unordered_set<int> elements(set.begin(), set.end());
    
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            int a = set[i];
            int c = set[j];
            int sum = a + c;
            
            if (sum % 2 == 0) {
                int b = sum / 2;
                if (b != a && b != c && elements.count(b)) {
                    std::ostringstream oss;
                    oss << "Found 3-AP: (" << a << ", " << b << ", " << c << ")";
                    return VerifyResult::fail(oss.str());
                }
            }
        }
    }
    
    return VerifyResult::ok();
}

VerifyResult verify_optimal_size(const std::vector<int>& set, int n, int expected_size) {
    if (static_cast<int>(set.size()) != expected_size) {
        std::ostringstream oss;
        oss << "Size mismatch: got " << set.size() << ", expected " << expected_size;
        return VerifyResult::fail(oss.str());
    }
    return VerifyResult::ok();
}

VerifyResult verify_solution(const std::vector<int>& set, int n, int expected_size) {
    for (int x : set) {
        if (x < 1 || x > n) {
            std::ostringstream oss;
            oss << "Element " << x << " out of range [1, " << n << "]";
            return VerifyResult::fail(oss.str());
        }
    }
    
    std::vector<int> sorted_set = set;
    std::sort(sorted_set.begin(), sorted_set.end());
    for (size_t i = 1; i < sorted_set.size(); ++i) {
        if (sorted_set[i] == sorted_set[i-1]) {
            std::ostringstream oss;
            oss << "Duplicate element: " << sorted_set[i];
            return VerifyResult::fail(oss.str());
        }
    }
    
    auto result = verify_3ap_free(set);
    if (!result.valid) return result;
    
    return verify_optimal_size(set, n, expected_size);
}

VerifyResult verify_all_solutions(const std::vector<std::vector<int>>& solutions, 
                                   int n, int expected_size) {
    for (size_t i = 0; i < solutions.size(); ++i) {
        auto result = verify_solution(solutions[i], n, expected_size);
        if (!result.valid) {
            std::ostringstream oss;
            oss << "Solution " << i << ": " << result.error_message;
            return VerifyResult::fail(oss.str());
        }
    }
    return VerifyResult::ok();
}

}
