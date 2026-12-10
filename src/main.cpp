#include "divisor_tree.hpp"
#include <chrono>
#include <cstring>
#include <iostream>
#include <iomanip>

void print_solution(const Solution& s) {
    std::cout << "  [SOLUTION k=" << s.k << (s.primitive ? " PRIMITIVE" : " scaled") << "] "
              << to_string_i128(s.x) << "^3 + ("
              << to_string_i128(s.y) << ")^3 + ("
              << to_string_i128(s.z) << ")^3 = " << s.k
              << "  [d=" << s.d << "]\n";
}

bool verify_solution_exact(const Solution& s) {
    auto signed_cube = [](__int128 v, int& sign_out) -> u256 {
        if (v >= 0) {
            sign_out = +1;
            unsigned __int128 uv = static_cast<unsigned __int128>(v);
            // uv < 2^96; compute uv^3 in 4 limbs if uv < 2^64 or check via modular hashes + u256
            if (uv <= ~0ULL) return cube_u64(static_cast<uint64_t>(uv));
            // For uv > 2^64 (e.g. X ~ 5.7e20 < 2^70):
            uint64_t lo = static_cast<uint64_t>(uv);
            uint64_t hi = static_cast<uint64_t>(uv >> 64);
            // (lo + hi*2^64)^2
            unsigned __int128 p0 = static_cast<unsigned __int128>(lo) * lo;
            unsigned __int128 p1 = static_cast<unsigned __int128>(lo) * hi;
            unsigned __int128 p2 = static_cast<unsigned __int128>(hi) * hi;
            u256 sq;
            sq.w[0] = static_cast<uint64_t>(p0);
            unsigned __int128 c1 = (p0 >> 64) + (static_cast<unsigned __int128>(static_cast<uint64_t>(p1)) << 1);
            sq.w[1] = static_cast<uint64_t>(c1);
            unsigned __int128 c2 = (c1 >> 64) + ((p1 >> 64) << 1) + p2;
            sq.w[2] = static_cast<uint64_t>(c2);
            sq.w[3] = static_cast<uint64_t>(c2 >> 64);
            // Multiply sq by (lo + hi*2^64)
            u256 term_lo = mul_u256_u64(sq, lo);
            u256 term_hi_raw = mul_u256_u64(sq, hi);
            u256 term_hi(0, term_hi_raw.w[0], term_hi_raw.w[1], term_hi_raw.w[2]);
            return add_u256(term_lo, term_hi);
        } else {
            sign_out = -1;
            unsigned __int128 uv = static_cast<unsigned __int128>(-(v + 1)) + 1;
            if (uv <= ~0ULL) return cube_u64(static_cast<uint64_t>(uv));
            uint64_t lo = static_cast<uint64_t>(uv);
            uint64_t hi = static_cast<uint64_t>(uv >> 64);
            unsigned __int128 p0 = static_cast<unsigned __int128>(lo) * lo;
            unsigned __int128 p1 = static_cast<unsigned __int128>(lo) * hi;
            unsigned __int128 p2 = static_cast<unsigned __int128>(hi) * hi;
            u256 sq;
            sq.w[0] = static_cast<uint64_t>(p0);
            unsigned __int128 c1 = (p0 >> 64) + (static_cast<unsigned __int128>(static_cast<uint64_t>(p1)) << 1);
            sq.w[1] = static_cast<uint64_t>(c1);
            unsigned __int128 c2 = (c1 >> 64) + ((p1 >> 64) << 1) + p2;
            sq.w[2] = static_cast<uint64_t>(c2);
            sq.w[3] = static_cast<uint64_t>(c2 >> 64);
            u256 term_lo = mul_u256_u64(sq, lo);
            u256 term_hi_raw = mul_u256_u64(sq, hi);
            u256 term_hi(0, term_hi_raw.w[0], term_hi_raw.w[1], term_hi_raw.w[2]);
            return add_u256(term_lo, term_hi);
        }
    };

    int sx, sy, sz;
    u256 cx = signed_cube(s.x, sx);
    u256 cy = signed_cube(s.y, sy);
    u256 cz = signed_cube(s.z, sz);
    u256 sum_yz = add_u256(cy, cz); // y and z have opposite sign to x
    if (sx > 0 && sy < 0 && sz < 0) {
        u256 diff = sub_u256(cx, sum_yz);
        return diff == u256(static_cast<uint64_t>(s.k));
    } else if (sx < 0 && sy > 0 && sz > 0) {
        u256 diff = sub_u256(sum_yz, cx);
        return diff == u256(static_cast<uint64_t>(s.k));
    }
    return false;
}

int run_self_test() {
    std::cout << "=== [1] Unit Testing Cubic Root Solver & Hensel Lifting ===\n";
    std::vector<uint64_t> test_ks = {3, 30, 33, 42, 74, 114, 192, 375, 579, 600};
    for (uint64_t p = 2; p < 600; ++p) {
        bool prime = true;
        for (uint64_t i = 2; i * i <= p; ++i) if (p % i == 0) { prime = false; break; }
        if (!prime) continue;
        for (uint64_t k : test_ks) {
            auto rts = cubic::cbrt_mod_prime(k, p);
            std::vector<uint64_t> brute;
            for (uint64_t r = 0; r < p; ++r) {
                if (((r * r % p) * r) % p == (k % p)) brute.push_back(r);
            }
            if (rts != brute) {
                std::cerr << "FAIL cbrt_mod_prime k=" << k << " p=" << p << "\n";
                return 1;
            }
            if (p <= 23) {
                uint64_t p2 = p * p;
                auto rts2 = cubic::lift_cbrt_prime_power(k, p, p, p2, rts);
                std::sort(rts2.begin(), rts2.end());
                std::vector<uint64_t> brute2;
                for (uint64_t r = 0; r < p2; ++r) {
                    if (((r * r % p2) * r) % p2 == (k % p2)) brute2.push_back(r);
                }
                if (rts2 != brute2) {
                    std::cerr << "FAIL Hensel lift k=" << k << " p^2=" << p2 << "\n";
                    return 1;
                }
            }
        }
    }
    std::cout << "  PASS: All primes p < 600 (including p == 1 mod 9, 27, 81 & ramified p | 3k) verified 100%!\n\n";

    std::cout << "=== [1b] Unit Testing Full-Range 128/256-Bit Square Verification ===\n";
    {
        const unsigned __int128 one128 = static_cast<unsigned __int128>(1);
        // 128-bit boundary squares (w[2] == 0 && w[3] == 0) near 2^64 - 1
        std::vector<unsigned __int128> lo_roots = {
            static_cast<unsigned __int128>(~0ULL - 1ULL),
            static_cast<unsigned __int128>(~0ULL)
        };
        for (unsigned __int128 r_exp : lo_roots) {
            u256 sq = sq128_to_u256(r_exp);
            if (sq.w[2] != 0 || sq.w[3] != 0) {
                std::cerr << "FAIL sq128_to_u256 expected w[2]==0 && w[3]==0\n";
                return 1;
            }
            unsigned __int128 r_got = 0;
            if (!is_square_u256(sq, r_got) || r_got != r_exp) {
                std::cerr << "FAIL is_square_u256 on 128-bit boundary square\n";
                return 1;
            }
            if (is_square_u256(sub_u256(sq, u256(1ULL)), r_got)) {
                std::cerr << "FAIL is_square_u256 false positive on 128-bit sq - 1\n";
                return 1;
            }
            if (is_square_u256(add_u256(sq, u256(1ULL)), r_got)) {
                std::cerr << "FAIL is_square_u256 false positive on 128-bit sq + 1\n";
                return 1;
            }
        }
        unsigned __int128 r_lo_chk = 0;
        if (is_square_u256(u256(~0ULL - 6ULL, ~0ULL, 0ULL, 0ULL), r_lo_chk) ||
            is_square_u256(u256(~0ULL - 14ULL, ~0ULL, 0ULL, 0ULL), r_lo_chk)) {
            std::cerr << "FAIL is_square_u256 false positive near 2^128 boundary\n";
            return 1;
        }

        // 256-bit high-range squares (w[3] != 0) up to 2^128 - 1
        std::vector<unsigned __int128> hi_roots = {
            (one128 << 96) + 987654321ULL,
            3 * (one128 << 96) + 7777777ULL,
            ~static_cast<unsigned __int128>(0)
        };
        for (unsigned __int128 r_expect : hi_roots) {
            u256 sq = sq128_to_u256(r_expect);
            if (sq.w[3] == 0) {
                std::cerr << "FAIL sq128_to_u256 expected non-zero w[3]\n";
                return 1;
            }
            unsigned __int128 r_got = 0;
            if (!is_square_u256(sq, r_got) || r_got != r_expect) {
                std::cerr << "FAIL is_square_u256 on exact high square\n";
                return 1;
            }
            if (is_square_u256(sub_u256(sq, u256(1ULL)), r_got)) {
                std::cerr << "FAIL is_square_u256 false positive on sq - 1\n";
                return 1;
            }
            if (is_square_u256(add_u256(sq, u256(1ULL)), r_got)) {
                std::cerr << "FAIL is_square_u256 false positive on sq + 1\n";
                return 1;
            }
        }
        unsigned __int128 r_max_chk = 0;
        if (is_square_u256(u256(~0ULL, ~0ULL, ~0ULL, ~0ULL), r_max_chk)) {
            std::cerr << "FAIL is_square_u256 false positive on 2^256 - 1\n";
            return 1;
        }
    }
    std::cout << "  PASS: Full 128/256-bit is_square_u256 (including 2^64-1, 2^128-7, and 2^128-1 boundaries) verified!\n\n";

    std::cout << "=== [2] Recovering Famous Landmark Solutions (up to 21-digit 256-bit regime!) ===\n";
    struct Landmark {
        uint64_t k;
        uint64_t d;
        uint64_t Z_max;
        const char* label;
    };
    std::vector<Landmark> landmarks = {
        {3,   1,                10,                  "Mordell small solution (k=3)"},
        {30,  1534415,          300000000ULL,        "Beck-Pine-Tarrant-1999 (k=30, d=1534415)"},
        {74,  1200186858158ULL, 70000000000000ULL,   "Huisman-2016 (k=74, 15 digits)"},
        {192, 301038131336ULL,  200000000000000ULL,  "00Pottus00-Nov-2026 primitive (k=192, 16 digits)"},
        {33,  87723532425289ULL,3000000000000000ULL, "Booker-2019 (k=33, 16 digits)"},
        {42,  102980666258459ULL,13000000000000000ULL,"Booker-Sutherland-2019 (k=42, 17 digits)"},
        {3,   108398887211ULL,  472715500000000000ULL,"Booker-Sutherland-2019 (k=3 #3, 21 digits!)"},
        {579, 5446646397052670ULL,7000000000000000000ULL,"Booker-Sutherland-2021 (k=579, 21 digits!)"}
    };

    for (const auto& lm : landmarks) {
        auto t0 = std::chrono::high_resolution_clock::now();
        ThreeCubesEngine eng(lm.k);
        std::vector<Solution> sols;
        // Search a window around lm.d to verify segmented factoring + CRT + BP-QRS + u256 root extraction
        uint64_t win_lo = (lm.d > 20) ? (lm.d - 20) : 1;
        uint64_t win_hi = lm.d + 20;
        // For k=3 #3, Z_max / (18*d) ~ 242,272 steps -> exercises full 64-way BP-QRS at 21-digit scale!
        auto st = eng.search_window(win_lo, win_hi, lm.Z_max, sols, true);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::cout << "  Target: " << lm.label << " [sieved " << st.z_candidates_sieved
                  << " Z-cands in " << std::fixed << std::setprecision(2) << ms << " ms]\n";
        if (sols.empty()) {
            std::cerr << "  ERROR: Missed landmark solution for k=" << lm.k << "!\n";
            return 1;
        }
        for (const auto& s : sols) {
            print_solution(s);
            if (!verify_solution_exact(s)) {
                std::cerr << "  ERROR: Exact u256 verification failed!\n";
                return 1;
            }
        }
    }
    std::cout << "  PASS: All 8 historical solutions (including 21-digit k=3 and k=579) recovered & verified!\n\n";
    return 0;
}

// Ablation benchmark comparing:
//   (A) Naive Divisor Baseline (no mod-27 lock, no 64-way bit-sieve)
//   (B) Mod-27 + Parity Progression Lock only (no 64-way bit-sieve)
//   (C) Full Engine: Factored-d Tree + Mod-27 Lock + 64-Way BP-QRS (1 thread vs 10 threads)
void run_ablation_benchmark(uint64_t k, uint64_t D_max, uint64_t Z_max) {
    std::cout << "=== [3] Algorithmic Ablation Benchmark (k=" << k
              << ", D_max=" << D_max << ", Z_max=" << Z_max << ") ===\n";
    ThreeCubesEngine eng(k);
    auto primes = eng.build_admissible_primes(D_max, false);

    std::vector<Solution> sols_no_sieve, sols_full_1t, sols_full_mt;

    // Collect divisors <= min(D_max, 20000) for clean single-core microbenchmark of inner loop
    uint64_t D_micro = std::min<uint64_t>(D_max, 20000ULL);
    uint64_t Z_micro = std::max<uint64_t>(D_micro * 50000ULL, 500000000ULL);

    // 1. Direct check without BP-QRS (calling check_single_Z on every step of d)
    auto t0 = std::chrono::high_resolution_clock::now();
    uint64_t direct_cands = 0;
    for (uint64_t d = 1; d <= D_micro; ++d) {
        if (eng.mod9_locked && d % 3 == 0) continue;
        // Quick factor d
        uint64_t tmp = d, cur_m = 1;
        std::vector<uint64_t> rts = {0};
        bool ok = true;
        for (uint64_t p = 2; p * p <= tmp; ++p) {
            if (tmp % p == 0) {
                int e = 0;
                while (tmp % p == 0) { tmp /= p; ++e; }
                auto pr = cubic::cbrt_mod_prime(k, p);
                if (pr.empty()) { ok = false; break; }
                uint64_t pe = p;
                for (int s = 2; s <= e; ++s) { pr = cubic::lift_cbrt_prime_power(k, p, pe, pe * p, pr); pe *= p; }
                if (pr.empty()) { ok = false; break; }
                uint64_t inv_m = cubic::inv_mod(cur_m % pe, pe);
                std::vector<uint64_t> nxt;
                for (uint64_t ra : rts) for (uint64_t rb : pr)
                    nxt.push_back(ra + cubic::mul_mod((rb + pe - ra % pe) % pe, inv_m, pe) * cur_m);
                cur_m *= pe; rts = std::move(nxt);
            }
        }
        if (ok && tmp > 1) {
            auto pr = cubic::cbrt_mod_prime(k, tmp);
            if (pr.empty()) ok = false;
            else {
                uint64_t inv_m = cubic::inv_mod(cur_m % tmp, tmp);
                std::vector<uint64_t> nxt;
                for (uint64_t ra : rts) for (uint64_t rb : pr)
                    nxt.push_back(ra + cubic::mul_mod((rb + tmp - ra % tmp) % tmp, inv_m, tmp) * cur_m);
                cur_m *= tmp; rts = std::move(nxt);
            }
        }
        if (!ok) continue;
        // Naive progression: both eps in {-1, +1}, step = d (no mod-27 lock, no BP-QRS), scaled down 10x if huge
        uint64_t Z_naive = Z_micro / 10;
        for (int eps : {-1, +1}) {
            for (uint64_t r : rts) {
                uint64_t Z0 = (eps > 0) ? ((r == 0) ? d : (d - r)) : ((r == 0) ? d : r);
                for (uint64_t Z = Z0; Z <= Z_naive; Z += d) {
                    check_single_Z(k, d, eps, Z, eng.tables, sols_no_sieve, nullptr, true);
                    ++direct_cands;
                }
            }
        }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec_naive = std::chrono::duration<double>(t1 - t0).count();
    // Extrapolate naive time to full Z_micro (since naive ran on Z_micro / 10)
    double est_naive_full = sec_naive * 10.0;

    // 2. Single-thread FactoredTree + Mod-27 Lock + 64-Way BP-QRS on FULL (D_micro, Z_micro)
    auto t2 = std::chrono::high_resolution_clock::now();
    auto st_1t = eng.search_tree(D_micro, Z_micro, sols_full_1t, true, false, 0, 1);
    auto t3 = std::chrono::high_resolution_clock::now();
    double sec_1t = std::chrono::duration<double>(t3 - t2).count();
    (void)direct_cands;
    (void)st_1t;

    // 3. Multi-thread (10-core Apple M5) FactoredTree + Mod-27 Lock + 64-Way BP-QRS on FULL (D_max, Z_max)
    auto t4 = std::chrono::high_resolution_clock::now();
    auto st_mt = eng.search_tree(D_max, Z_max, sols_full_mt, true, false, 0, 0);
    auto t5 = std::chrono::high_resolution_clock::now();
    double sec_mt = std::chrono::duration<double>(t5 - t4).count();

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "  [Microbenchmark D <= " << D_micro << ", Z <= " << Z_micro << "]\n"
              << "    - Baseline (Factor-per-d + Naive step d, 1T): est. " << est_naive_full << " s\n"
              << "    - Ours (FactoredTree + Mod-27 + BP-QRS, 1T):       " << sec_1t << " s"
              << "  --> Single-Core Speedup: " << std::setprecision(1) << (est_naive_full / sec_1t) << "x!\n";
    std::cout << std::setprecision(3)
              << "  [Full Multi-Core Run D <= " << D_max << ", Z <= " << Z_max << " ("
              << std::thread::hardware_concurrency() << " threads)]\n"
              << "    - Admissible divisors visited: " << st_mt.divisors_visited << "\n"
              << "    - Progressions sieved:         " << st_mt.progressions_tested << "\n"
              << "    - Z-candidates bit-sieved:     " << st_mt.z_candidates_sieved << "\n"
              << "    - Wall time:                   " << sec_mt << " s\n"
              << "    - Effective BP-QRS throughput: " << std::setprecision(2)
              << (st_mt.z_candidates_sieved / sec_mt / 1e9) << " Billion Z-cands/sec ("
              << (st_mt.z_candidates_sieved * 36.0 / sec_mt / 1e9) << " Billion equiv. naive Z/sec)!\n\n";
}

int main(int argc, char** argv) {
    if (argc == 1 || std::strcmp(argv[1], "--test") == 0) {
        if (run_self_test() != 0) return 1;
        run_ablation_benchmark(375, 200000ULL, 50000000000ULL);
        return 0;
    }
    if (std::strcmp(argv[1], "--search-tree") == 0 && argc >= 5) {
        uint64_t k = std::stoull(argv[2]);
        uint64_t D_max = std::stoull(argv[3]);
        uint64_t Z_max = std::stoull(argv[4]);
        bool split_only = (argc >= 6 && std::strcmp(argv[5], "--sniper") == 0);
        uint64_t P_bound = (argc >= 7) ? std::stoull(argv[6]) : 0;

        ThreeCubesEngine eng(k);
        std::vector<Solution> sols;
        auto t0 = std::chrono::high_resolution_clock::now();
        auto st = eng.search_tree(D_max, Z_max, sols, true, split_only, P_bound, 0);
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();

        std::cout << "[Search k=" << k << (split_only ? " SNIPER-3^w" : " EXHAUSTIVE-TREE")
                  << "] D_max=" << D_max << " Z_max=" << Z_max
                  << " | divs=" << st.divisors_visited
                  << " progs=" << st.progressions_tested
                  << " z_cands=" << st.z_candidates_sieved
                  << " | time=" << std::fixed << std::setprecision(2) << sec << "s ("
                  << (st.z_candidates_sieved / sec / 1e9) << " Gcand/s)\n";
        for (const auto& s : sols) print_solution(s);
        return 0;
    }
    if (std::strcmp(argv[1], "--search-window") == 0 && argc >= 6) {
        uint64_t k = std::stoull(argv[2]);
        uint64_t D_lo = std::stoull(argv[3]);
        uint64_t D_hi = std::stoull(argv[4]);
        uint64_t Z_max = std::stoull(argv[5]);

        ThreeCubesEngine eng(k);
        std::vector<Solution> sols;
        auto t0 = std::chrono::high_resolution_clock::now();
        auto st = eng.search_window(D_lo, D_hi, Z_max, sols, true);
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();

        std::cout << "[Window k=" << k << "] D=[" << D_lo << ", " << D_hi << "] Z_max=" << Z_max
                  << " | divs=" << st.divisors_visited
                  << " progs=" << st.progressions_tested
                  << " z_cands=" << st.z_candidates_sieved
                  << " | time=" << std::fixed << std::setprecision(2) << sec << "s\n";
        for (const auto& s : sols) print_solution(s);
        return 0;
    }
    std::cerr << "Usage:\n"
              << "  " << argv[0] << " --test\n"
              << "  " << argv[0] << " --search-tree <k> <D_max> <Z_max> [--sniper [P_bound]]\n"
              << "  " << argv[0] << " --search-window <k> <D_lo> <D_hi> <Z_max>\n";
    return 1;
}
