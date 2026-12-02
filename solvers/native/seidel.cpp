// Exact, integer-scaled Schur tests. Python checks coefficient ranges first.
#include <cstdint>
#include <algorithm>
#include <vector>

extern "C" int seidel_rows(int n, int r, int dimension, int64_t scale,
                           const int64_t* a, const int64_t* b,
                           int8_t* rows, int8_t* ranks) {
    if (r < 1 || r > 20 || r > dimension || scale <= 0) return -1;
    // int64 coefficients, r<=20: every product/sum fits signed int128.
    using Wide = __int128;
    std::vector<int> s(r, -1);
    s[0] = 1;
    std::vector<Wide> y(r, 0);
    Wide q = 0;
    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < r; ++j) y[i] += Wide(a[i*r+j])*s[j];
        q += s[i]*y[i];
    }
    int count = 0;
    const uint64_t patterns = uint64_t(1) << (r-1);
    for (uint64_t k = 0; k < patterns; ++k) {
        if (k) {
            const int j = 1 + __builtin_ctzll(k);
            const int old = s[j];
            q += -4*old*y[j] + 4*Wide(a[j*r+j]);
            for (int i = 0; i < r; ++i) y[i] -= 2*old*Wide(a[i*r+j]);
            s[j] = -old;
        }
        if (q > scale || (q < scale && r == dimension)) continue;
        bool valid = true;
        for (int i = 0; i < n; ++i) {
            Wide value = 0;
            for (int j = 0; j < r; ++j) value += Wide(b[i*r+j])*s[j];
            if (value != scale && value != -Wide(scale)) { valid = false; break; }
            rows[count*n+i] = value == scale ? 1 : -1;
        }
        if (valid) ranks[count++] = r + (q < scale);
    }
    return count;
}

// Bounded search only: sample distinct oriented patterns in a seeded permutation.
// Unlike seidel_rows this does NOT claim exhaustive extension coverage.
extern "C" int seidel_rows_sampled(int n, int r, int dimension, int64_t scale,
                                    const int64_t* a, const int64_t* b,
                                    uint64_t seed, int limit, int8_t* rows, int8_t* ranks) {
    if (r < 1 || r > 62 || r > dimension || scale <= 0 || limit < 1) return -1;
    using Wide = __int128; // r<=62 and int64 coefficients cannot overflow these sums.
    const uint64_t mask = (uint64_t(1) << (r-1))-1;
    const uint64_t step = ((seed ^ (seed >> 29)) * 0x9e3779b97f4a7c15ULL) | 1;
    const uint64_t start = seed ^ (seed >> 17);
    const uint64_t count_patterns = std::min<uint64_t>(limit, mask+1);
    std::vector<int> s(r, 1);
    int count = 0;
    for (uint64_t k = 0; k < count_patterns; ++k) {
        const uint64_t bits = (start + k*step) & mask;
        for (int j = 1; j < r; ++j) s[j] = (bits >> (j-1)) & 1 ? 1 : -1;
        Wide q = 0;
        for (int i = 0; i < r; ++i)
            for (int j = 0; j < r; ++j) q += Wide(a[i*r+j])*s[i]*s[j];
        if (q > scale || (q < scale && r == dimension)) continue;
        bool valid = true;
        for (int i = 0; i < n; ++i) {
            Wide value = 0;
            for (int j = 0; j < r; ++j) value += Wide(b[i*r+j])*s[j];
            if (value != scale && value != -Wide(scale)) { valid = false; break; }
            rows[count*n+i] = value == scale ? 1 : -1;
        }
        if (valid) ranks[count++] = r + (q < scale);
    }
    return count;
}
