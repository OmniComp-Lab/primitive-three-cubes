#pragma once
#include "u256_math.hpp"
#include "cubic_modular.hpp"
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#include <cstdint>
#include <vector>
#include <mutex>
#include <iostream>

struct Solution {
    int64_t k;
    __int128 x, y, z;
    uint64_t d;
    bool primitive;
};

class SieveTables {
public:
    static constexpr int NUM_PRIMES = 10;
    static constexpr uint32_t PRIMES[NUM_PRIMES] = {5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    uint64_t qr_mask[64]{};
    // Fast bitmask filters for post-division square tests
    uint64_t sq_mod64 = 0;
    uint64_t sq_mod63 = 0;

    SieveTables() {
        for (uint32_t p : PRIMES) {
            uint64_t m = 0;
            for (uint32_t s = 0; s < p; ++s) {
                m |= (1ULL << ((s * s) % p));
            }
            qr_mask[p] = m;
        }
        for (uint64_t s = 0; s < 64; ++s) sq_mod64 |= (1ULL << ((s * s) & 63ULL));
        for (uint64_t s = 0; s < 63; ++s) sq_mod63 |= (1ULL << ((s * s) % 63ULL));
    }

    template <uint32_t L>
    inline void build_prime_mask64(
        uint64_t k, uint64_t d, int eps, uint64_t Z0, uint64_t M, uint64_t out_tbl[L]
    ) const {
        if (d % L == 0) {
            for (uint32_t i = 0; i < L; ++i) out_tbl[i] = ~0ULL;
            return;
        }
        uint32_t d_mod = static_cast<uint32_t>(d % L);
        uint32_t d2_mod = (d_mod * d_mod) % L;
        // Inverse of d mod L via Fermat's Little Theorem (L <= 37)
        uint32_t d_inv = 1, base = d_mod, exp = L - 2;
        while (exp > 0) {
            if (exp & 1U) d_inv = (d_inv * base) % L;
            base = (base * base) % L;
            exp >>= 1;
        }
        uint32_t k_mod = static_cast<uint32_t>(k % L);
        uint32_t z = static_cast<uint32_t>(Z0 % L);
        uint32_t step = static_cast<uint32_t>(M % L);
        uint64_t qrm = qr_mask[L];

        uint64_t pat = 0;
        for (uint32_t j = 0; j < L; ++j) {
            uint32_t z3 = (z * z * z) % L;
            uint32_t zk = (eps > 0) ? ((z3 + k_mod) % L) : ((z3 + L - k_mod) % L);
            uint32_t fourQ = (4U * zk * d_inv) % L;
            uint32_t diff = (fourQ + L - d2_mod) % L;
            uint32_t val = (3U * diff) % L;
            if ((qrm >> val) & 1ULL) {
                pat |= (1ULL << j);
            }
            z += step;
            if (z >= L) z -= L;
        }

        // Tile pat across 64 bits for offset 0
        uint64_t w0 = pat;
        for (uint32_t sh = L; sh < 64; sh += L) {
            w0 |= (pat << sh);
        }
        out_tbl[0] = w0;
        for (uint32_t r = 1; r < L; ++r) {
            uint32_t bit63_idx = (r + 63U) % L;
            uint64_t top_bit = ((pat >> bit63_idx) & 1ULL) << 63;
            out_tbl[r] = (out_tbl[r - 1] >> 1) | top_bit;
        }
    }
};

inline uint64_t gcd_u128(unsigned __int128 a, unsigned __int128 b) {
    while (b != 0) {
        unsigned __int128 t = a % b;
        a = b;
        b = t;
    }
    return static_cast<uint64_t>(a);
}

// Exact verification of a single candidate Z for (k, d, eps)
inline void check_single_Z(
    uint64_t k, uint64_t d, int eps, uint64_t Z,
    const SieveTables& tables,
    std::vector<Solution>& out_solutions,
    std::mutex* mtx = nullptr,
    bool primitive_only = false
) {
    // Ultra-fast 128-bit path when 12*(Z^3 + k) < 2^128 <=> Z <= 2,000,000,000,000 (2e12), root < 2^63
    if (Z <= 2000000000000ULL) {
        unsigned __int128 z2 = static_cast<unsigned __int128>(Z) * Z;
        unsigned __int128 z3 = z2 * Z;
        unsigned __int128 num;
        if (eps > 0) {
            num = z3 + k;
        } else {
            if (z3 < k) return;
            num = z3 - k;
        }
        unsigned __int128 Q = num / d;
        if (Q * d != num) return;
        unsigned __int128 fourQ = Q << 2;
        unsigned __int128 d2 = static_cast<unsigned __int128>(d) * d;
        if (fourQ < d2) return;
        unsigned __int128 diff = fourQ - d2;
        if (diff <= (static_cast<unsigned __int128>(-1) / 3)) {
            unsigned __int128 target = diff * 3;
            if (!((tables.sq_mod64 >> (static_cast<uint64_t>(target) & 63ULL)) & 1ULL)) return;
            uint64_t r63 = static_cast<uint64_t>(target % 63ULL);
            if (!((tables.sq_mod63 >> r63) & 1ULL)) return;

            uint64_t root = static_cast<uint64_t>(std::sqrt(static_cast<long double>(target)));
            if (root > 0) root = static_cast<uint64_t>((root + target / root) >> 1);
            while (static_cast<unsigned __int128>(root) * root > target) --root;
            while (static_cast<unsigned __int128>(root + 1) * (root + 1) <= target) ++root;
            if (static_cast<unsigned __int128>(root) * root != target) return;

            if (root % 3 != 0) return;
            uint64_t twoY_d = root / 3;
            if (twoY_d <= d || ((twoY_d - d) & 1ULL) != 0) return;
            unsigned __int128 Y = (twoY_d - d) >> 1;
            unsigned __int128 X = Y + d;
            uint64_t g = gcd_u128(gcd_u128(X, Y), Z);
            if (primitive_only && g > 1) return;

            __int128 x = (eps > 0) ? static_cast<__int128>(X) : -static_cast<__int128>(X);
            __int128 y = (eps > 0) ? -static_cast<__int128>(Y) : static_cast<__int128>(Y);
            __int128 z = (eps > 0) ? -static_cast<__int128>(Z) : static_cast<__int128>(Z);

            Solution sol{static_cast<int64_t>(k), x, y, z, d, (g == 1)};
            if (mtx) {
                std::lock_guard<std::mutex> lk(*mtx);
                out_solutions.push_back(sol);
            } else {
                out_solutions.push_back(sol);
            }
            return;
        }
    }

    // Ultra-fast single-candidate QR pre-filter mod (5, 7, 11, 13) before 256-bit division!
    // Rejects >94% of non-squares in ~10 integer cycles!
    for (uint32_t L : {5u, 7u, 11u, 13u}) {
        if (d % L != 0ULL) {
            uint32_t z_m = static_cast<uint32_t>(Z % L);
            uint32_t z3_m = (z_m * z_m * z_m) % L;
            uint32_t k_m = static_cast<uint32_t>(k % L);
            uint32_t zk = (eps > 0) ? ((z3_m + k_m) % L) : ((z3_m + L - k_m) % L);
            uint32_t d_m = static_cast<uint32_t>(d % L);
            uint32_t d_inv = 1u, b = d_m, e = L - 2u;
            while (e > 0u) { if (e & 1u) d_inv = (d_inv * b) % L; b = (b * b) % L; e >>= 1u; }
            uint32_t val = (3u * ((4u * zk * d_inv + L - ((d_m * d_m) % L)) % L)) % L;
            if (!((tables.qr_mask[L] >> val) & 1ULL)) return;
        }
    }

    // General 256-bit register path (overflow-free up to Z ~ 1.8e19)
    u256 z3 = cube_u64(Z);
    u256 uk(k);
    u256 num;
    if (eps > 0) {
        num = add_u256(z3, uk);
    } else {
        if (z3 < uk) return;
        num = sub_u256(z3, uk);
    }
    uint64_t rem = 0;
    u256 Q = divrem_u256_u64(num, d, rem);
    if (rem != 0) return;

    u256 fourQ = shl2_u256(Q);
    u256 d2(static_cast<unsigned __int128>(d) * d);
    if (fourQ < d2) return;
    u256 diff = sub_u256(fourQ, d2);
    u256 target = mul_u256_u64(diff, 3);

    if (!((tables.sq_mod64 >> (target.w[0] & 63ULL)) & 1ULL)) return;

    unsigned __int128 S = 0;
    if (!is_square_u256(target, S)) return;
    if (S % 3 != 0) return;
    unsigned __int128 twoY_d = S / 3;
    if (twoY_d <= d || ((twoY_d - d) & 1ULL) != 0) return;

    unsigned __int128 Y = (twoY_d - d) >> 1;
    unsigned __int128 X = Y + d;
    uint64_t g = gcd_u128(gcd_u128(X, Y), Z);
    if (primitive_only && g > 1) return;

    __int128 x = (eps > 0) ? static_cast<__int128>(X) : -static_cast<__int128>(X);
    __int128 y = (eps > 0) ? -static_cast<__int128>(Y) : static_cast<__int128>(Y);
    __int128 z = (eps > 0) ? -static_cast<__int128>(Z) : static_cast<__int128>(Z);

    Solution sol{static_cast<int64_t>(k), x, y, z, d, (g == 1)};
    if (mtx) {
        std::lock_guard<std::mutex> lk(*mtx);
        out_solutions.push_back(sol);
    } else {
        out_solutions.push_back(sol);
    }
}

// 64-Way Bit-Parallel Quadratic-Residue Sieve over Z_m = Z0 + m * M (0 <= m < N)
inline uint64_t sieve_progression_bp_qrs(
    uint64_t k, uint64_t d, int eps, uint64_t Z0, uint64_t M, uint64_t Z_max,
    const SieveTables& tables,
    std::vector<Solution>& out_solutions,
    std::mutex* mtx = nullptr,
    bool primitive_only = false
) {
    if (Z0 > Z_max) return 0;
    uint64_t N = (Z_max - Z0) / M + 1;

    // Short progression fast-path
    if (N < 64) {
        uint64_t Z = Z0;
        for (uint64_t m = 0; m < N; ++m, Z += M) {
            check_single_Z(k, d, eps, Z, tables, out_solutions, mtx, primitive_only);
        }
        return N;
    }

    // Build L1-resident 64-bit sieve tables for 10 auxiliary primes
    uint64_t t5[5], t7[7], t11[11], t13[13], t17[17];
    uint64_t t19[19], t23[23], t29[29], t31[31], t37[37];
    tables.build_prime_mask64<5>(k, d, eps, Z0, M, t5);
    tables.build_prime_mask64<7>(k, d, eps, Z0, M, t7);
    tables.build_prime_mask64<11>(k, d, eps, Z0, M, t11);
    tables.build_prime_mask64<13>(k, d, eps, Z0, M, t13);
    tables.build_prime_mask64<17>(k, d, eps, Z0, M, t17);
    tables.build_prime_mask64<19>(k, d, eps, Z0, M, t19);
    tables.build_prime_mask64<23>(k, d, eps, Z0, M, t23);
    tables.build_prime_mask64<29>(k, d, eps, Z0, M, t29);
    tables.build_prime_mask64<31>(k, d, eps, Z0, M, t31);
    tables.build_prime_mask64<37>(k, d, eps, Z0, M, t37);

    uint32_t r5 = 0, r7 = 0, r11 = 0, r13 = 0, r17 = 0;
    uint32_t r19 = 0, r23 = 0, r29 = 0, r31 = 0, r37 = 0;
    uint64_t m_base = 0;

#ifdef __ARM_NEON
    // 128-Way ARM64 NEON SIMD Vectorized Sieve (4-pipe tree-reduced vandq_u64 + vmaxvq_u32)
    if (N >= 256) {
        uint64x2_t v5[5], v7[7], v11[11], v13[13], v17[17];
        uint64x2_t v19[19], v23[23], v29[29], v31[31], v37[37];
        auto pack128 = [](const uint64_t* t, uint64x2_t* v, uint32_t L) {
            uint32_t sh = 64U % L;
            for (uint32_t i = 0; i < L; ++i) {
                uint64_t pair[2] = {t[i], t[(i + sh) % L]};
                v[i] = vld1q_u64(pair);
            }
        };
        pack128(t5, v5, 5);   pack128(t7, v7, 7);   pack128(t11, v11, 11);
        pack128(t13, v13, 13); pack128(t17, v17, 17); pack128(t19, v19, 19);
        pack128(t23, v23, 23); pack128(t29, v29, 29); pack128(t31, v31, 31);
        pack128(t37, v37, 37);

        uint64_t blocks128 = N >> 7;
        for (uint64_t b128 = 0; b128 < blocks128; ++b128, m_base += 128) {
            uint64x2_t s0 = vandq_u64(v5[r5], v7[r7]);
            uint64x2_t s1 = vandq_u64(v11[r11], v13[r13]);
            uint64x2_t s2 = vandq_u64(v17[r17], v19[r19]);
            uint64x2_t s3 = vandq_u64(v23[r23], v29[r29]);
            uint64x2_t s4 = vandq_u64(v31[r31], v37[r37]);
            s0 = vandq_u64(s0, s1);
            s2 = vandq_u64(s2, s3);
            uint64x2_t surv128 = vandq_u64(vandq_u64(s0, s2), s4);

            if (__builtin_expect(vmaxvq_u32(vreinterpretq_u32_u64(surv128)) != 0, 0)) {
                uint64_t lanes[2];
                vst1q_u64(lanes, surv128);
                for (uint32_t half = 0; half < 2; ++half) {
                    uint64_t sv = lanes[half];
                    uint64_t base_h = m_base + (half << 6);
                    while (sv != 0) {
                        uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(sv));
                        sv &= (sv - 1);
                        check_single_Z(k, d, eps, Z0 + (base_h + bit) * M, tables, out_solutions, mtx, primitive_only);
                    }
                }
            }
            // Branchless compile-time constant modular increments (128 % L)
            r5 += 3;  if (r5 >= 5) r5 -= 5;
            r7 += 2;  if (r7 >= 7) r7 -= 7;
            r11 += 7; if (r11 >= 11) r11 -= 11;
            r13 += 11; if (r13 >= 13) r13 -= 13;
            r17 += 9; if (r17 >= 17) r17 -= 17;
            r19 += 14; if (r19 >= 19) r19 -= 19;
            r23 += 13; if (r23 >= 23) r23 -= 23;
            r29 += 12; if (r29 >= 29) r29 -= 29;
            r31 += 4; if (r31 >= 31) r31 -= 31;
            r37 += 17; if (r37 >= 37) r37 -= 37;
        }
    }
#endif

    uint64_t rem_after_128 = (N - m_base) >> 6;
    for (uint64_t blk = 0; blk < rem_after_128; ++blk, m_base += 64) {
        uint64_t surv = t5[r5] & t7[r7] & t11[r11] & t13[r13] & t17[r17]
                      & t19[r19] & t23[r23] & t29[r29] & t31[r31] & t37[r37];
        if (__builtin_expect(surv != 0, 0)) {
            while (surv != 0) {
                uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(surv));
                surv &= (surv - 1);
                uint64_t Z = Z0 + (m_base + bit) * M;
                check_single_Z(k, d, eps, Z, tables, out_solutions, mtx, primitive_only);
            }
        }
        // Branchless compile-time constant modular increments (64 % L)
        r5 += 4;  if (r5 >= 5) r5 -= 5;
        r7 += 1;  if (r7 >= 7) r7 -= 7;
        r11 += 9; if (r11 >= 11) r11 -= 11;
        r13 += 12; if (r13 >= 13) r13 -= 13;
        r17 += 13; if (r17 >= 17) r17 -= 17;
        r19 += 7;  if (r19 >= 19) r19 -= 19;
        r23 += 18; if (r23 >= 23) r23 -= 23;
        r29 += 6;  if (r29 >= 29) r29 -= 29;
        r31 += 2;  if (r31 >= 31) r31 -= 31;
        r37 += 27; if (r37 >= 37) r37 -= 37;
    }

    // Tail elements
    if (m_base < N) {
        uint32_t rem_cnt = static_cast<uint32_t>(N - m_base);
        uint64_t tail_mask = (rem_cnt == 64) ? ~0ULL : ((1ULL << rem_cnt) - 1ULL);
        uint64_t surv = t5[r5] & t7[r7] & t11[r11] & t13[r13] & t17[r17]
                      & t19[r19] & t23[r23] & t29[r29] & t31[r31] & t37[r37] & tail_mask;
        while (surv != 0) {
            uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(surv));
            surv &= (surv - 1);
            uint64_t Z = Z0 + (m_base + bit) * M;
            check_single_Z(k, d, eps, Z, tables, out_solutions, mtx, primitive_only);
        }
    }
    return N;
}
