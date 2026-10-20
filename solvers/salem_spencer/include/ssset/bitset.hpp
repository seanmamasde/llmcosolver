#pragma once

#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

namespace ssset {

inline int popcount64(uint64_t x) noexcept { return __builtin_popcountll(x); }
inline int ctz64(uint64_t x) noexcept { return __builtin_ctzll(x); }

class Bitset256 {
public:
    static constexpr size_t NUM_WORDS = 4;
    uint64_t data[NUM_WORDS] = {0, 0, 0, 0};

    Bitset256() = default;
    
    void clear() noexcept {
        data[0] = data[1] = data[2] = data[3] = 0;
    }

    bool test(size_t pos) const noexcept {
        return (data[pos >> 6] >> (pos & 63)) & 1ULL;
    }

    void set(size_t pos) noexcept {
        data[pos >> 6] |= (1ULL << (pos & 63));
    }

    void reset(size_t pos) noexcept {
        data[pos >> 6] &= ~(1ULL << (pos & 63));
    }

    void flip(size_t pos) noexcept {
        data[pos >> 6] ^= (1ULL << (pos & 63));
    }

    size_t count() const noexcept {
        return popcount64(data[0]) + popcount64(data[1]) + 
               popcount64(data[2]) + popcount64(data[3]);
    }

    bool none() const noexcept {
        return (data[0] | data[1] | data[2] | data[3]) == 0;
    }

    bool any() const noexcept {
        return !none();
    }

    Bitset256 operator&(const Bitset256& other) const noexcept {
        Bitset256 result;
        result.data[0] = data[0] & other.data[0];
        result.data[1] = data[1] & other.data[1];
        result.data[2] = data[2] & other.data[2];
        result.data[3] = data[3] & other.data[3];
        return result;
    }

    Bitset256 operator|(const Bitset256& other) const noexcept {
        Bitset256 result;
        result.data[0] = data[0] | other.data[0];
        result.data[1] = data[1] | other.data[1];
        result.data[2] = data[2] | other.data[2];
        result.data[3] = data[3] | other.data[3];
        return result;
    }

    Bitset256 operator^(const Bitset256& other) const noexcept {
        Bitset256 result;
        result.data[0] = data[0] ^ other.data[0];
        result.data[1] = data[1] ^ other.data[1];
        result.data[2] = data[2] ^ other.data[2];
        result.data[3] = data[3] ^ other.data[3];
        return result;
    }

    Bitset256 operator~() const noexcept {
        Bitset256 result;
        result.data[0] = ~data[0];
        result.data[1] = ~data[1];
        result.data[2] = ~data[2];
        result.data[3] = ~data[3];
        return result;
    }

    Bitset256& operator&=(const Bitset256& other) noexcept {
        data[0] &= other.data[0];
        data[1] &= other.data[1];
        data[2] &= other.data[2];
        data[3] &= other.data[3];
        return *this;
    }

    Bitset256& operator|=(const Bitset256& other) noexcept {
        data[0] |= other.data[0];
        data[1] |= other.data[1];
        data[2] |= other.data[2];
        data[3] |= other.data[3];
        return *this;
    }

    bool operator==(const Bitset256& other) const noexcept {
        return data[0] == other.data[0] && data[1] == other.data[1] &&
               data[2] == other.data[2] && data[3] == other.data[3];
    }

    bool operator<(const Bitset256& other) const noexcept {
        for (int i = NUM_WORDS - 1; i >= 0; --i) {
            if (data[i] != other.data[i]) return data[i] < other.data[i];
        }
        return false;
    }

    int find_first() const noexcept {
        for (size_t i = 0; i < NUM_WORDS; ++i) {
            if (data[i]) {
                return static_cast<int>(i * 64 + ctz64(data[i]) + 1);
            }
        }
        return 0;
    }

    int find_next(int pos) const noexcept {
        size_t idx = pos >> 6;
        size_t bit = pos & 63;
        
        uint64_t mask = data[idx] >> bit;
        if (mask) {
            int offset = ctz64(mask);
            if (offset > 0) {
                return pos + offset;
            }
        }
        
        for (size_t i = idx + 1; i < NUM_WORDS; ++i) {
            if (data[i]) {
                return static_cast<int>(i * 64 + ctz64(data[i]) + 1);
            }
        }
        return 0;
    }

    template<typename Func>
    void for_each_set(Func&& func) const {
        for (size_t i = 0; i < NUM_WORDS; ++i) {
            uint64_t word = data[i];
            while (word) {
                int bit = ctz64(word);
                func(static_cast<int>(i * 64 + bit + 1));
                word &= word - 1;
            }
        }
    }

    std::vector<int> to_vector() const {
        std::vector<int> result;
        result.reserve(count());
        for_each_set([&](int pos) { result.push_back(pos); });
        return result;
    }

    void set_range(int n) noexcept {
        clear();
        for (int i = 1; i <= n && i <= 256; ++i) {
            set(i - 1);
        }
    }

    void mask_range(int n) noexcept {
        if (n >= 256) return;
        int full_words = n / 64;
        int remaining = n % 64;
        
        for (size_t i = full_words + 1; i < NUM_WORDS; ++i) {
            data[i] = 0;
        }
        if (remaining > 0 && full_words < static_cast<int>(NUM_WORDS)) {
            data[full_words] &= (1ULL << remaining) - 1;
        }
    }
};

class DynamicBitset {
    std::vector<uint64_t> data_;
    size_t size_;

public:
    explicit DynamicBitset(size_t n = 0) : data_((n + 63) / 64, 0), size_(n) {}

    void resize(size_t n) {
        data_.resize((n + 63) / 64, 0);
        size_ = n;
    }

    void clear() noexcept {
        std::fill(data_.begin(), data_.end(), 0ULL);
    }

    bool test(size_t pos) const noexcept {
        return (data_[pos >> 6] >> (pos & 63)) & 1ULL;
    }

    void set(size_t pos) noexcept {
        data_[pos >> 6] |= (1ULL << (pos & 63));
    }

    void reset(size_t pos) noexcept {
        data_[pos >> 6] &= ~(1ULL << (pos & 63));
    }

    size_t count() const noexcept {
        size_t cnt = 0;
        for (auto w : data_) cnt += popcount64(w);
        return cnt;
    }

    bool none() const noexcept {
        for (auto w : data_) if (w) return false;
        return true;
    }

    DynamicBitset operator&(const DynamicBitset& other) const {
        DynamicBitset result(size_);
        for (size_t i = 0; i < data_.size(); ++i) {
            result.data_[i] = data_[i] & other.data_[i];
        }
        return result;
    }

    DynamicBitset& operator&=(const DynamicBitset& other) noexcept {
        for (size_t i = 0; i < data_.size(); ++i) {
            data_[i] &= other.data_[i];
        }
        return *this;
    }

    DynamicBitset& operator|=(const DynamicBitset& other) noexcept {
        for (size_t i = 0; i < data_.size(); ++i) {
            data_[i] |= other.data_[i];
        }
        return *this;
    }
    
    DynamicBitset operator|(const DynamicBitset& other) const {
        DynamicBitset result(size_);
        for (size_t i = 0; i < data_.size(); ++i) {
            result.data_[i] = data_[i] | other.data_[i];
        }
        return result;
    }
    
    DynamicBitset operator~() const {
        DynamicBitset result(size_);
        for (size_t i = 0; i < data_.size(); ++i) {
            result.data_[i] = ~data_[i];
        }
        return result;
    }
    
    bool operator<(const DynamicBitset& other) const noexcept {
        for (int i = static_cast<int>(data_.size()) - 1; i >= 0; --i) {
            if (data_[i] != other.data_[i]) return data_[i] < other.data_[i];
        }
        return false;
    }
    
    size_t get_size() const noexcept { return size_; }

    template<typename Func>
    void for_each_set(Func&& func) const {
        for (size_t i = 0; i < data_.size(); ++i) {
            uint64_t word = data_[i];
            while (word) {
                int bit = ctz64(word);
                func(static_cast<int>(i * 64 + bit + 1));
                word &= word - 1;
            }
        }
    }

    std::vector<int> to_vector() const {
        std::vector<int> result;
        result.reserve(count());
        for_each_set([&](int pos) { result.push_back(pos); });
        return result;
    }

    void set_range(int n) {
        clear();
        for (int i = 1; i <= n && static_cast<size_t>(i) <= size_; ++i) {
            set(i - 1);
        }
    }
};

}
