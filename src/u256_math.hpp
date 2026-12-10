#pragma once
#include <cstdint>
#include <cmath>
#include <array>
#include <string>
#include <algorithm>

// Register-resident 256-bit unsigned integer for overflow-free Z^3 up to Z ~ 3e25
// Compiles directly to ARM64 MUL / UMULH / ADDS / ADCS without GMP heap overhead.
struct u256 {
    uint64_t w[4]; // little-endian limbs: w[0] + w[1]*2^64 + w[2]*2^128 + w[3]*2^192

    constexpr u256() : w{0, 0, 0, 0} {}
    constexpr explicit u256(uint64_t v) : w{v, 0, 0, 0} {}
    constexpr u256(unsigned __int128 v) : w{static_cast<uint64_t>(v), static_cast<uint64_t>(v >> 64), 0, 0} {}
    constexpr u256(uint64_t w0, uint64_t w1, uint64_t w2, uint64_t w3) : w{w0, w1, w2, w3} {}

    inline bool is_zero() const { return (w[0] | w[1] | w[2] | w[3]) == 0; }

    inline bool operator>=(const u256& o) const {
        for (int i = 3; i >= 0; --i) {
            if (w[i] != o.w[i]) return w[i] > o.w[i];
        }
        return true;
    }

    inline bool operator==(const u256& o) const {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
    }

    inline bool operator<(const u256& o) const { return !(*this >= o); }
};

inline u256 add_u256(const u256& a, const u256& b) {
    u256 r;
    unsigned __int128 c = 0;
    for (int i = 0; i < 4; ++i) {
        c += static_cast<unsigned __int128>(a.w[i]) + b.w[i];
        r.w[i] = static_cast<uint64_t>(c);
        c >>= 64;
    }
    return r;
}

inline u256 sub_u256(const u256& a, const u256& b) {
    u256 r;
    unsigned __int128 borrow = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned __int128 av = a.w[i];
        unsigned __int128 bv = b.w[i] + borrow;
        if (av >= bv) {
            r.w[i] = static_cast<uint64_t>(av - bv);
            borrow = 0;
        } else {
            r.w[i] = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) + av - bv);
            borrow = 1;
        }
    }
    return r;
}

inline u256 shl2_u256(const u256& a) {
    u256 r;
    r.w[0] = a.w[0] << 2;
    r.w[1] = (a.w[1] << 2) | (a.w[0] >> 62);
    r.w[2] = (a.w[2] << 2) | (a.w[1] >> 62);
    r.w[3] = (a.w[3] << 2) | (a.w[2] >> 62);
    return r;
}

inline u256 mul_u256_u64(const u256& a, uint64_t b) {
    u256 r;
    unsigned __int128 c = 0;
    for (int i = 0; i < 4; ++i) {
        c += static_cast<unsigned __int128>(a.w[i]) * b;
        r.w[i] = static_cast<uint64_t>(c);
        c >>= 64;
    }
    return r;
}

// Compute exact z^3 for z up to 2^64 - 1 (result < 2^192, fits in 3 limbs)
inline u256 cube_u64(uint64_t z) {
    unsigned __int128 z2 = static_cast<unsigned __int128>(z) * z;
    uint64_t z2_lo = static_cast<uint64_t>(z2);
    uint64_t z2_hi = static_cast<uint64_t>(z2 >> 64);

    unsigned __int128 p0 = static_cast<unsigned __int128>(z2_lo) * z;
    unsigned __int128 p1 = static_cast<unsigned __int128>(z2_hi) * z + (p0 >> 64);
    return u256(static_cast<uint64_t>(p0), static_cast<uint64_t>(p1), static_cast<uint64_t>(p1 >> 64), 0);
}

// Divide u256 by uint64_t d, returning quotient and setting rem
inline u256 divrem_u256_u64(const u256& a, uint64_t d, uint64_t& rem) {
    u256 q;
    unsigned __int128 cur = 0;
    for (int i = 3; i >= 0; --i) {
        cur = (cur << 64) | a.w[i];
        q.w[i] = static_cast<uint64_t>(cur / d);
        cur %= d;
    }
    rem = static_cast<uint64_t>(cur);
    return q;
}

inline u256 sq128_to_u256(unsigned __int128 u) {
    uint64_t u0 = static_cast<uint64_t>(u);
    uint64_t u1 = static_cast<uint64_t>(u >> 64);
    unsigned __int128 p0 = static_cast<unsigned __int128>(u0) * u0;
    unsigned __int128 mid = static_cast<unsigned __int128>(u0) * u1;
    unsigned __int128 p2 = static_cast<unsigned __int128>(u1) * u1;
    // p0 + (mid << 65) + (p2 << 128)
    u256 res;
    res.w[0] = static_cast<uint64_t>(p0);
    unsigned __int128 m_lo = static_cast<uint64_t>(mid);
    unsigned __int128 m_hi = static_cast<uint64_t>(mid >> 64);
    unsigned __int128 c1 = (p0 >> 64) + (m_lo << 1);
    res.w[1] = static_cast<uint64_t>(c1);
    unsigned __int128 c2 = (c1 >> 64) + (m_hi << 1) + static_cast<uint64_t>(p2);
    res.w[2] = static_cast<uint64_t>(c2);
    res.w[3] = static_cast<uint64_t>((c2 >> 64) + (p2 >> 64));
    return res;
}

// Exact square test for u256 across the full 256-bit range (square root < 2^128 fits in unsigned __int128)
inline bool is_square_u256(const u256& v, unsigned __int128& root_out) {
    if (v.is_zero()) {
        root_out = 0;
        return true;
    }
    // Fast 2-adic & mod-64 quadratic residue filter:
    // Any odd square is == 1 (mod 8); check trailing zeros first.
    if ((v.w[0] & 7ULL) != 1ULL) {
        if ((v.w[0] & 3ULL) != 0ULL) return false; // 2 or 3 mod 4 -> never square
    }
    // If fits in 128 bits (cases up to Z ~ 2e12, safe across all x < 2^128):
    if (v.w[2] == 0 && v.w[3] == 0) {
        unsigned __int128 x = (static_cast<unsigned __int128>(v.w[1]) << 64) | v.w[0];
        long double s = std::sqrt(static_cast<long double>(x));
        unsigned __int128 r = (s >= 18446744073709551616.0L)
                            ? static_cast<unsigned __int128>(~0ULL)
                            : static_cast<unsigned __int128>(static_cast<uint64_t>(s));
        // One Newton-Raphson refinement step in 128-bit
        if (r > 0) r = (r + x / r) >> 1;
        if (r > ~0ULL) r = ~0ULL;
        // Adjust by +-1 if needed due to rounding
        while (r * r > x) --r;
        while (r < ~0ULL && (r + 1) * (r + 1) <= x) ++r;
        if (r * r == x) {
            root_out = r;
            return true;
        }
        return false;
    }
    // General 256-bit case: v < 2^256 -> root < 2^128
    const unsigned __int128 max_u128 = ~static_cast<unsigned __int128>(0);
    long double approx = std::ldexp(static_cast<long double>(v.w[3]), 192)
                       + std::ldexp(static_cast<long double>(v.w[2]), 128)
                       + std::ldexp(static_cast<long double>(v.w[1]), 64)
                       + static_cast<long double>(v.w[0]);
    long double s_ld = std::sqrt(approx);
    long double hi_ld = std::floor(std::ldexp(s_ld, -64));
    unsigned __int128 r;
    if (hi_ld >= 18446744073709551616.0L) {
        r = max_u128;
    } else {
        uint64_t hi = static_cast<uint64_t>(hi_ld);
        long double rem_ld = s_ld - std::ldexp(static_cast<long double>(hi), 64);
        uint64_t lo = (rem_ld <= 0.0L) ? 0ULL
                    : ((rem_ld >= 18446744073709551616.0L) ? ~0ULL : static_cast<uint64_t>(rem_ld));
        r = (static_cast<unsigned __int128>(hi) << 64) | lo;
        if (r == 0) r = 1;
    }

    // Binary search in a safe window around the floating-point estimate
    unsigned __int128 delta = (r >> 48) + 8;
    unsigned __int128 low = (r > delta) ? (r - delta) : 1;
    unsigned __int128 high = (max_u128 - r < delta) ? max_u128 : (r + delta);
    while (low <= high) {
        unsigned __int128 mid = low + ((high - low) >> 1);
        u256 sq = sq128_to_u256(mid);
        if (sq == v) {
            root_out = mid;
            return true;
        }
        if (sq < v) {
            if (mid == max_u128) break;
            low = mid + 1;
        } else {
            if (mid == 0) break;
            high = mid - 1;
        }
    }
    return false;
}

inline std::string to_string_u128(unsigned __int128 v) {
    if (v == 0) return "0";
    std::string s;
    while (v > 0) {
        s.push_back(static_cast<char>('0' + (v % 10)));
        v /= 10;
    }
    std::reverse(s.begin(), s.end());
    return s;
}

inline std::string to_string_i128(__int128 v) {
    if (v < 0) {
        unsigned __int128 uv = static_cast<unsigned __int128>(-(v + 1)) + 1;
        return "-" + to_string_u128(uv);
    }
    return to_string_u128(static_cast<unsigned __int128>(v));
}
