#pragma once
#include <cstdint>
#include <vector>
#include <array>
#include <algorithm>
#include <numeric>

namespace cubic {

#ifdef __CUDA_ARCH__
#define CUBIC_HD __host__ __device__ __forceinline__
#else
#define CUBIC_HD inline
#endif

// 64-bit Divisionless Montgomery Modular Arithmetic for odd moduli m < 2^62
struct Mont64 {
    uint64_t m;
    uint64_t neg_inv; // m * neg_inv == -1 (mod 2^64)
    uint64_t one;     // 2^64 mod m

    CUBIC_HD explicit Mont64(uint64_t mod) : m(mod) {
        uint64_t inv = 1ULL;
        for (int i = 0; i < 6; ++i) inv *= (2ULL - mod * inv);
        neg_inv = 0ULL - inv;
        one = (0ULL - mod) % mod;
    }

    CUBIC_HD uint64_t mul(uint64_t a, uint64_t b) const {
#ifdef __CUDA_ARCH__
        uint64_t t_lo = a * b;
        uint64_t t_hi = __umul64hi(a, b);
        uint64_t q = t_lo * neg_inv;
        uint64_t mp_hi = __umul64hi(q, m);
#else
        unsigned __int128 T = static_cast<unsigned __int128>(a) * b;
        uint64_t t_lo = static_cast<uint64_t>(T);
        uint64_t t_hi = static_cast<uint64_t>(T >> 64);
        uint64_t q = t_lo * neg_inv;
        uint64_t mp_hi = static_cast<uint64_t>((static_cast<unsigned __int128>(q) * m) >> 64);
#endif
        uint64_t res = t_hi + mp_hi + (t_lo != 0ULL ? 1ULL : 0ULL);
        return (res >= m) ? (res - m) : res;
    }

    CUBIC_HD uint64_t from_mont(uint64_t x_m) const {
#ifdef __CUDA_ARCH__
        uint64_t q = x_m * neg_inv;
        uint64_t mp_hi = __umul64hi(q, m);
#else
        uint64_t q = x_m * neg_inv;
        uint64_t mp_hi = static_cast<uint64_t>((static_cast<unsigned __int128>(q) * m) >> 64);
#endif
        uint64_t res = mp_hi + (x_m != 0ULL ? 1ULL : 0ULL);
        return (res >= m) ? (res - m) : res;
    }

    // Fast conversion to Montgomery domain when x < 4096 and m < 2^50 (zero 128-bit div!)
    CUBIC_HD uint64_t to_mont_small(uint64_t x) const {
        if (x < 4096ULL && m < (1ULL << 50)) {
            return (x * one) % m;
        }
#ifdef __CUDA_ARCH__
        // Double-and-reduce 64 bits without 128-bit division on GPU
        uint64_t v = x % m;
        for (int i = 0; i < 64; ++i) {
            v <<= 1;
            if (v >= m) v -= m;
        }
        return v;
#else
        return static_cast<uint64_t>((static_cast<unsigned __int128>(x % m) * one) % m);
#endif
    }

    CUBIC_HD uint64_t pow_mont(uint64_t base_m, uint64_t exp) const {
        uint64_t res = one;
        while (exp > 0ULL) {
            if (exp & 1ULL) res = mul(res, base_m);
            base_m = mul(base_m, base_m);
            exp >>= 1;
        }
        return res;
    }
};

// Zero-allocation, divisionless Montgomery cube-root solver mod prime p (< 2^60).
// Works identically on Host CPU and CUDA Device! Returns 0, 1, or 3 sorted roots in out[0..2].
CUBIC_HD size_t cbrt_mod_prime_arr(uint64_t c_in, uint64_t p, uint64_t out[3]) {
    uint64_t c = (c_in < p) ? c_in : (c_in % p);
    if (c == 0ULL) { out[0] = 0ULL; return 1; }
    if (p == 2ULL) { out[0] = 1ULL; return 1; }
    if (p == 3ULL) { out[0] = c;    return 1; }

    Mont64 mt(p);
    uint64_t c_m = mt.to_mont_small(c);

    if (p % 3ULL == 2ULL) {
        uint64_t exp = (p >> 1) + ((p + 1ULL) / 6ULL); // exact (2p - 1)/3 without u128!
        // Wait: check (2p - 1)/3: write p = 3q + 2 => (6q + 3)/3 = 2q + 1 = 2*(p/3) + 1!
        exp = 2ULL * (p / 3ULL) + 1ULL;
        out[0] = mt.from_mont(mt.pow_mont(c_m, exp));
        return 1;
    }

    uint64_t pm1_3 = (p - 1ULL) / 3ULL;
    if (mt.pow_mont(c_m, pm1_3) != mt.one) {
        return 0;
    }

    uint64_t omega_m = mt.one;
    uint64_t g_m = mt.one; // start at 1, add mt.one each step -> 2, 3, 4... in Mont domain!
    for (uint64_t g = 2ULL; g < p; ++g) {
        g_m += mt.one;
        if (g_m >= p) g_m -= p;
        uint64_t w = mt.pow_mont(g_m, pm1_3);
        if (w != mt.one) {
            omega_m = w;
            break;
        }
    }

    uint64_t r1_m = 0ULL;
    uint64_t p_mod9 = p % 9ULL;
    if (p_mod9 == 4ULL) {
        // p = 9q + 4 => (2p + 1)/9 = 2q + 1 = 2*(p/9) + 1
        uint64_t exp = 2ULL * (p / 9ULL) + 1ULL;
        r1_m = mt.pow_mont(c_m, exp);
    } else if (p_mod9 == 7ULL) {
        uint64_t exp = (p + 2ULL) / 9ULL;
        r1_m = mt.pow_mont(c_m, exp);
    } else {
        uint64_t t = p - 1ULL;
        int s = 0;
        while (t % 3ULL == 0ULL) { t /= 3ULL; ++s; }

        uint64_t z_m = mt.one;
        while (true) {
            z_m += mt.one;
            if (z_m >= p) z_m -= p;
            if (mt.pow_mont(z_m, pm1_3) != mt.one) break;
        }
        uint64_t c_gen = mt.pow_mont(z_m, t);

        uint64_t r_m, b_m;
        if (t % 3ULL == 1ULL) {
            r_m = mt.pow_mont(c_m, 2ULL * (t / 3ULL) + 1ULL);
            b_m = mt.pow_mont(c_m, 2ULL * t);
        } else {
            r_m = mt.pow_mont(c_m, (t + 1ULL) / 3ULL);
            b_m = mt.pow_mont(c_m, t);
        }

        uint64_t c3 = mt.mul(mt.mul(c_gen, c_gen), c_gen);
        for (int i = s - 1; i >= 1; --i) {
            uint64_t exp_check = 1ULL;
            for (int j = 0; j < i - 1; ++j) exp_check *= 3ULL;
            uint64_t d_val = mt.pow_mont(b_m, exp_check);
            if (d_val != mt.one) {
                uint64_t base_test = mt.pow_mont(c3, exp_check);
                int j_pick = (base_test == d_val) ? 2 : 1;
                for (int u = 0; u < j_pick; ++u) {
                    r_m = mt.mul(r_m, c_gen);
                    b_m = mt.mul(b_m, c3);
                }
            }
            c_gen = c3;
            c3 = mt.mul(mt.mul(c_gen, c_gen), c_gen);
        }
        r1_m = r_m;
    }

    uint64_t r2_m = mt.mul(r1_m, omega_m);
    uint64_t r3_m = mt.mul(r2_m, omega_m);
    uint64_t a0 = mt.from_mont(r1_m);
    uint64_t a1 = mt.from_mont(r2_m);
    uint64_t a2 = mt.from_mont(r3_m);
    if (a0 > a1) { uint64_t tmp = a0; a0 = a1; a1 = tmp; }
    if (a1 > a2) { uint64_t tmp = a1; a1 = a2; a2 = tmp; }
    if (a0 > a1) { uint64_t tmp = a0; a0 = a1; a1 = tmp; }
    out[0] = a0; out[1] = a1; out[2] = a2;
    return 3;
}

inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t m) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % m);
}

inline uint64_t pow_mod(uint64_t base, uint64_t exp, uint64_t mod) {
    if (mod <= 1ULL) return 0ULL;
    if ((mod & 1ULL) != 0ULL && mod < (1ULL << 60)) {
        Mont64 mt(mod);
        return mt.from_mont(mt.pow_mont(mt.to_mont_small(base), exp));
    }
    uint64_t res = 1 % mod;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) res = mul_mod(res, base, mod);
        base = mul_mod(base, base, mod);
        exp >>= 1;
    }
    return res;
}

// Extended GCD: returns g = gcd(a, b), sets x, y such that a*x + b*y = g
inline int64_t ext_gcd(int64_t a, int64_t b, int64_t& x, int64_t& y) {
    if (b == 0) {
        x = 1;
        y = 0;
        return a;
    }
    int64_t x1, y1;
    int64_t g = ext_gcd(b, a % b, x1, y1);
    x = y1;
    y = x1 - (a / b) * y1;
    return g;
}

inline uint64_t inv_mod(uint64_t a, uint64_t m) {
    int64_t x, y;
    ext_gcd(static_cast<int64_t>(a % m), static_cast<int64_t>(m), x, y);
    int64_t r = x % static_cast<int64_t>(m);
    if (r < 0) r += static_cast<int64_t>(m);
    return static_cast<uint64_t>(r);
}

// Solve r^3 == c (mod p) for prime p, returning 0, 1, or 3 roots in [0, p-1].
// Uses Adleman-Manders-Miller / Generalized Tonelli-Shanks for p == 1 (mod 9).
inline std::vector<uint64_t> cbrt_mod_prime(uint64_t c_in, uint64_t p) {
    if (p < (1ULL << 60)) {
        uint64_t buf[3];
        size_t n = cbrt_mod_prime_arr(c_in, p, buf);
        return std::vector<uint64_t>(buf, buf + n);
    }
    uint64_t c = c_in % p;
    if (c == 0) return {0};
    if (p == 2) return {1};
    if (p == 3) return {c}; // since c^3 == c (mod 3)

    if (p % 3 == 2) {
        // Unique cube root: c^((2p - 1)/3) mod p
        uint64_t exp = (static_cast<unsigned __int128>(2) * p - 1) / 3;
        return {pow_mod(c, exp, p)};
    }

    // p == 1 (mod 3): check cubic residue criterion
    uint64_t pm1_3 = (p - 1) / 3;
    if (pow_mod(c, pm1_3, p) != 1) {
        return {}; // No cube roots!
    }

    // Find a primitive cube root of unity omega != 1
    uint64_t omega = 1;
    for (uint64_t g = 2; g < p; ++g) {
        uint64_t w = pow_mod(g, pm1_3, p);
        if (w != 1) {
            omega = w;
            break;
        }
    }

    uint64_t r1 = 0;
    if (p % 9 == 4) {
        // 3 * ((2p + 1)/9) == 2(p-1)/3 + 1
        uint64_t exp = (static_cast<unsigned __int128>(2) * p + 1) / 9;
        r1 = pow_mod(c, exp, p);
    } else if (p % 9 == 7) {
        // 3 * ((p + 2)/9) == (p-1)/3 + 1
        uint64_t exp = (p + 2) / 9;
        r1 = pow_mod(c, exp, p);
    } else {
        // p == 1 (mod 9): write p - 1 = 3^s * t with 3 \nmid t (s >= 2)
        uint64_t t = p - 1;
        int s = 0;
        while (t % 3 == 0) {
            t /= 3;
            ++s;
        }
        // Find cubic non-residue z
        uint64_t z = 2;
        while (pow_mod(z, pm1_3, p) == 1) ++z;
        uint64_t c_gen = pow_mod(z, t, p); // order 3^s

        // Choose alpha in {1, 2} such that 3 | (alpha * t + 1) -> Wait: need 3 | (t * alpha - 1) or similar:
        // If t == 1 (mod 3), (2*t + 1) is divisible by 3: let r = c^((2t+1)/3), then r^3 = c^(2t+1) = c * (c^t)^2.
        // If t == 2 (mod 3), (t + 1) is divisible by 3: let r = c^((t+1)/3), then r^3 = c^(t+1) = c * c^t.
        uint64_t r, b;
        if (t % 3 == 1) {
            r = pow_mod(c, (2 * t + 1) / 3, p); // r^3 == c * (c^t)^2 -> need to cancel (c^t)^2
            b = pow_mod(c, 2 * t, p);           // r^3 == c * b, where b^(3^(s-1)) == 1
        } else {
            r = pow_mod(c, (t + 1) / 3, p);     // r^3 == c * c^t
            b = pow_mod(c, t, p);               // r^3 == c * b, where b^(3^(s-1)) == 1
        }
        // Now maintain r^3 == c * b (mod p) and reduce order of b from 3^(s-1) down to 1:
        // Directly adjust r -> r * (c_gen)^(-k) so (r_new)^3 = c * b * c_gen^(-3k)
        uint64_t c3 = mul_mod(mul_mod(c_gen, c_gen, p), c_gen, p); // order 3^(s-1)
        uint64_t inv_c_gen = inv_mod(c_gen, p);
        uint64_t inv_c3 = inv_mod(c3, p);

        for (int i = s - 1; i >= 1; --i) {
            // b has order dividing 3^i. Check b^(3^(i-1)) mod p in {1, omega, omega^2}
            uint64_t exp_check = 1;
            for (int j = 0; j < i - 1; ++j) exp_check *= 3;
            uint64_t d_val = pow_mod(b, exp_check, p);
            if (d_val != 1) {
                // Find j in {1, 2} such that (c3^j)^(3^(i-1)) == d_val
                uint64_t base_test = pow_mod(c3, exp_check, p);
                int j_pick = (base_test == d_val) ? 1 : 2;
                for (int u = 0; u < j_pick; ++u) {
                    r = mul_mod(r, inv_c_gen, p);
                    b = mul_mod(b, inv_c3, p);
                }
            }
            c_gen = c3;
            inv_c_gen = inv_c3;
            c3 = mul_mod(mul_mod(c_gen, c_gen, p), c_gen, p);
            inv_c3 = inv_mod(c3, p);
        }
        r1 = r;
    }

    uint64_t r2 = mul_mod(r1, omega, p);
    uint64_t r3 = mul_mod(r2, omega, p);
    std::vector<uint64_t> roots = {r1, r2, r3};
    std::sort(roots.begin(), roots.end());
    return roots;
}

// Lift all roots of r^3 == k (mod p^(e-1)) to mod p^e (exact for ALL p, including p | 3k)
inline std::vector<uint64_t> lift_cbrt_prime_power(
    uint64_t k, uint64_t p, uint64_t pe_prev, uint64_t pe_curr,
    const std::vector<uint64_t>& prev_roots
) {
    std::vector<uint64_t> next_roots;
    if (prev_roots.empty()) return next_roots;

    uint64_t k_mod = k % pe_curr;
    for (uint64_t r : prev_roots) {
        uint64_t deriv_mod_p = mul_mod(3 % p, mul_mod(r % p, r % p, p), p);
        if (deriv_mod_p != 0) {
            // Unique Hensel lift: r + j * pe_prev == r - (r^3 - k)/(3 r^2) (mod pe_curr)
            uint64_t r2 = mul_mod(r, r, pe_curr);
            uint64_t r3 = mul_mod(r2, r, pe_curr);
            uint64_t diff = (r3 >= k_mod) ? (r3 - k_mod) : (pe_curr - (k_mod - r3));
            uint64_t q = (diff / pe_prev) % p; // (r^3 - k) / p^(e-1) mod p
            uint64_t j = mul_mod((p - q) % p, inv_mod(deriv_mod_p, p), p);
            next_roots.push_back(r + j * pe_prev);
        } else {
            // Ramified case (only happens for tiny primes p | 3k): test j = 0 .. p-1 directly
            for (uint64_t j = 0; j < p; ++j) {
                uint64_t cand = r + j * pe_prev;
                uint64_t c2 = mul_mod(cand, cand, pe_curr);
                uint64_t c3 = mul_mod(c2, cand, pe_curr);
                if (c3 == k_mod) {
                    next_roots.push_back(cand);
                }
            }
        }
    }
    return next_roots;
}

} // namespace cubic
