#pragma once

#include <vector>
#include <string>

namespace ssset {

struct VerifyResult {
    bool valid;
    std::string error_message;
    
    static VerifyResult ok() { return {true, ""}; }
    static VerifyResult fail(const std::string& msg) { return {false, msg}; }
};

VerifyResult verify_3ap_free(const std::vector<int>& set);
VerifyResult verify_optimal_size(const std::vector<int>& set, int n, int expected_size);
VerifyResult verify_solution(const std::vector<int>& set, int n, int expected_size);
VerifyResult verify_all_solutions(const std::vector<std::vector<int>>& solutions, int n, int expected_size);

}
