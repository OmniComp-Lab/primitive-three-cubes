#pragma once
#include "bp_qrs_sieve.hpp"
#include <vector>
#include <thread>
#include <atomic>
#include <cmath>
#include <iostream>
#include <iomanip>

struct AdmissiblePrime {
    uint64_t p;
    uint8_t num_roots; // 1 or 3
    uint64_t roots[3]; // roots of r^3 == k (mod p)
};

class ThreeCubesEngine {
public:
    uint64_t k;
    bool mod9_locked; // true iff k == +-3 (mod 9)
    int delta_mod9;   // +1 if k%9==3, -1 if k%9==6
    SieveTables tables;

    explicit ThreeCubesEngine(uint64_t target_k) : k(target_k) {
        uint64_t r9 = k % 9;
        mod9_locked = (r9 == 3 || r9 == 6);
        delta_mod9 = (r9 == 3) ? 1 : -1;
    }

    // Emit and sieve all progressions for a single divisor d given all roots of r^3 == k (mod d)
    uint64_t process_divisor(
        uint64_t d,
        const uint64_t* roots,
        size_t n_roots,
        uint64_t Z_max,
        std::vector<Solution>& sols,
        std::mutex* mtx,
        bool primitive_only
    ) const {
        if (n_roots == 0) return 0;
        uint64_t candidates_checked = 0;

        uint64_t Z_min = (d > 100)
            ? static_cast<uint64_t>(static_cast<long double>(d) * 3.8473L)
            : 1ULL;
        if (Z_min > Z_max) return 0;

        if (mod9_locked) {
            if (d % 3 == 0) return 0;
            // Unique sign eps in {+1, -1} from eps == -delta * d (mod 3)
            uint64_t d3 = d % 3;
            int eps = 0;
            if (delta_mod9 == 1) {
                eps = (d3 == 1) ? -1 : +1;
            } else {
                eps = (d3 == 1) ? +1 : -1;
            }

            // Unique Z mod 9 from 9 * t == 6*d^3 - eps*k (mod 27), Z == 3*t + d (mod 9)
            int64_t d27 = static_cast<int64_t>(d % 27);
            int64_t d3_27 = (d27 * d27 * d27) % 27;
            int64_t k27 = static_cast<int64_t>(k % 27);
            int64_t num27 = (6 * d3_27 - eps * k27) % 27;
            if (num27 < 0) num27 += 27;
            uint64_t t_mod3 = static_cast<uint64_t>(num27 / 9) % 3;
            uint64_t z_mod9 = (3 * t_mod3 + (d % 9)) % 9;

            static constexpr uint64_t INV_MOD9[9] = {0, 1, 5, 0, 7, 2, 0, 4, 8};
            uint64_t inv_d9 = INV_MOD9[d % 9];

            unsigned __int128 M128 = static_cast<unsigned __int128>(d) * 9;
            bool odd_d = ((d & 1ULL) != 0);
            if (odd_d) M128 <<= 1; // M = 18 * d
            uint64_t target_parity = (k + 1ULL) & 1ULL;

            for (size_t i = 0; i < n_roots; ++i) {
                uint64_t r = roots[i];
                uint64_t rd = (eps > 0) ? ((r == 0) ? 0 : (d - r)) : r;
                uint64_t u = ((z_mod9 + 9 - (rd % 9)) * inv_d9) % 9;
                unsigned __int128 Z_base = static_cast<unsigned __int128>(rd) + static_cast<unsigned __int128>(u) * d;
                if (odd_d && (static_cast<uint64_t>(Z_base & 1ULL) != target_parity)) {
                    Z_base += static_cast<unsigned __int128>(d) * 9;
                }
                if (Z_base < Z_min) {
                    if (M128 > Z_max) continue;
                    unsigned __int128 diff = Z_min - Z_base;
                    unsigned __int128 jmp = (diff + M128 - 1) / M128;
                    Z_base += jmp * M128;
                }
                if (Z_base > Z_max) continue;
                uint64_t Z0 = static_cast<uint64_t>(Z_base);
                // If Z0 + M > Z_max, only Z0 itself is <= Z_max
                if (M128 > Z_max - Z0) {
                    check_single_Z(k, d, eps, Z0, tables, sols, mtx, primitive_only);
                    candidates_checked += 1;
                } else {
                    candidates_checked += sieve_progression_bp_qrs(
                        k, d, eps, Z0, static_cast<uint64_t>(M128), Z_max, tables, sols, mtx, primitive_only
                    );
                }
            }
        } else {
            // General k != +-4 (mod 9)
            bool odd_d = ((d & 1ULL) != 0);
            unsigned __int128 M128 = odd_d ? (static_cast<unsigned __int128>(d) << 1) : static_cast<unsigned __int128>(d);
            uint64_t target_parity = (k + 1ULL) & 1ULL;

            for (int eps : {-1, +1}) {
                for (size_t i = 0; i < n_roots; ++i) {
                    uint64_t r = roots[i];
                    uint64_t rd = (eps > 0) ? ((r == 0) ? 0 : (d - r)) : r;
                    unsigned __int128 Z_base = rd;
                    if (odd_d && (static_cast<uint64_t>(Z_base & 1ULL) != target_parity)) {
                        Z_base += d;
                    }
                    if (Z_base < Z_min) {
                        if (M128 > Z_max) continue;
                        unsigned __int128 diff = Z_min - Z_base;
                        unsigned __int128 jmp = (diff + M128 - 1) / M128;
                        Z_base += jmp * M128;
                    }
                    if (Z_base > Z_max) continue;
                    uint64_t Z0 = static_cast<uint64_t>(Z_base);
                    if (M128 > Z_max - Z0) {
                        check_single_Z(k, d, eps, Z0, tables, sols, mtx, primitive_only);
                        candidates_checked += 1;
                    } else {
                        candidates_checked += sieve_progression_bp_qrs(
                            k, d, eps, Z0, static_cast<uint64_t>(M128), Z_max, tables, sols, mtx, primitive_only
                        );
                    }
                }
            }
        }
        return candidates_checked;
    }

    // Build list of admissible primes up to P_max.
    // If split_primes_only == true, keeps ONLY primes p == 1 (mod 3) with 3 distinct cube roots (for 3^w sniper mode).
    std::vector<AdmissiblePrime> build_admissible_primes(uint64_t P_max, bool split_primes_only = false) const {
        std::vector<bool> is_comp(P_max + 1, false);
        std::vector<uint64_t> raw_primes;
        raw_primes.reserve(static_cast<size_t>(P_max / std::max(1.0, std::log(static_cast<double>(P_max))) * 1.15));
        for (uint64_t i = 2; i <= P_max; ++i) {
            if (!is_comp[i]) {
                raw_primes.push_back(i);
                if (i * i <= P_max) {
                    for (uint64_t j = i * i; j <= P_max; j += i) is_comp[j] = true;
                }
            }
        }

        std::vector<AdmissiblePrime> adm;
        adm.reserve(raw_primes.size() * 2 / 3);
        for (uint64_t p : raw_primes) {
            if (mod9_locked && p == 3) continue;
            auto rts = cubic::cbrt_mod_prime(k, p);
            if (rts.empty()) continue;
            if (split_primes_only && rts.size() < 3) continue;
            AdmissiblePrime ap{};
            ap.p = p;
            ap.num_roots = static_cast<uint8_t>(rts.size());
            for (size_t i = 0; i < rts.size(); ++i) ap.roots[i] = rts[i];
            adm.push_back(ap);
        }
        return adm;
    }

    // Multi-threaded Prime-Factored DFS Divisor Tree over d <= D_max
    struct SearchStats {
        uint64_t divisors_visited = 0;
        uint64_t progressions_tested = 0;
        uint64_t z_candidates_sieved = 0;
    };

    SearchStats search_tree(
        uint64_t D_max,
        uint64_t Z_max,
        std::vector<Solution>& out_solutions,
        bool primitive_only = false,
        bool split_primes_only = false,
        uint64_t P_bound_override = 0,
        unsigned num_threads = 0
    ) const {
        uint64_t P_max = (P_bound_override > 0) ? P_bound_override : D_max;
        auto primes = build_admissible_primes(P_max, split_primes_only);
        if (num_threads == 0) {
            num_threads = std::max(1u, std::thread::hardware_concurrency());
        }

        std::mutex sol_mtx;
        SearchStats total_stats{};

        // Check d = 1 first (unless split_primes_only)
        if (!split_primes_only && D_max >= 1) {
            uint64_t r1 = 0;
            total_stats.divisors_visited += 1;
            total_stats.progressions_tested += 1;
            total_stats.z_candidates_sieved += process_divisor(1, &r1, 1, Z_max, out_solutions, &sol_mtx, primitive_only);
        }

        std::atomic<size_t> next_idx{0};
        std::vector<SearchStats> thread_stats(num_threads);
        std::vector<std::thread> workers;

        auto dfs_worker = [&](unsigned tid) {
            SearchStats local{};
            // Recursive lambda expanding prime powers primes[idx..]
            auto dfs = [&](auto& self, size_t start_idx, uint64_t d_cur, const std::vector<uint64_t>& r_cur) -> void {
                for (size_t idx = start_idx; idx < primes.size(); ++idx) {
                    uint64_t p = primes[idx].p;
                    if (d_cur > D_max / p) break;

                    uint64_t pe = p;
                    std::vector<uint64_t> pe_roots(
                        primes[idx].roots, primes[idx].roots + primes[idx].num_roots
                    );

                    while (true) {
                        uint64_t d_next = d_cur * pe;
                        // Combine r_cur (mod d_cur) and pe_roots (mod pe) via CRT; gcd(d_cur, pe) == 1
                        uint64_t inv_d = cubic::inv_mod(d_cur % pe, pe);
                        std::vector<uint64_t> combined;
                        combined.reserve(r_cur.size() * pe_roots.size());
                        for (uint64_t ra : r_cur) {
                            uint64_t ra_mod = ra % pe;
                            for (uint64_t rb : pe_roots) {
                                uint64_t diff = (rb >= ra_mod) ? (rb - ra_mod) : (pe - (ra_mod - rb));
                                uint64_t u = cubic::mul_mod(diff, inv_d, pe);
                                combined.push_back(ra + u * d_cur);
                            }
                        }

                        local.divisors_visited += 1;
                        local.progressions_tested += combined.size();
                        local.z_candidates_sieved += process_divisor(
                            d_next, combined.data(), combined.size(), Z_max, out_solutions, &sol_mtx, primitive_only
                        );

                        // Recurse to larger primes
                        if (idx + 1 < primes.size() && d_next <= D_max / primes[idx + 1].p) {
                            self(self, idx + 1, d_next, combined);
                        }

                        // Lift to next power p^(e+1) if d_cur * p^(e+1) <= D_max
                        if (pe > (D_max / d_cur) / p) break;
                        uint64_t pe_next = pe * p;
                        pe_roots = cubic::lift_cbrt_prime_power(k, p, pe, pe_next, pe_roots);
                        if (pe_roots.empty()) break;
                        pe = pe_next;
                    }
                }
            };

            // Dynamic work-stealing over top-level prime index
            while (true) {
                size_t top_i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (top_i >= primes.size()) break;
                uint64_t p = primes[top_i].p;
                if (p > D_max) break;

                uint64_t pe = p;
                std::vector<uint64_t> pe_roots(
                    primes[top_i].roots, primes[top_i].roots + primes[top_i].num_roots
                );
                while (true) {
                    local.divisors_visited += 1;
                    local.progressions_tested += pe_roots.size();
                    local.z_candidates_sieved += process_divisor(
                        pe, pe_roots.data(), pe_roots.size(), Z_max, out_solutions, &sol_mtx, primitive_only
                    );

                    if (top_i + 1 < primes.size() && pe <= D_max / primes[top_i + 1].p) {
                        dfs(dfs, top_i + 1, pe, pe_roots);
                    }
                    if (pe > D_max / p) break;
                    uint64_t pe_next = pe * p;
                    pe_roots = cubic::lift_cbrt_prime_power(k, p, pe, pe_next, pe_roots);
                    if (pe_roots.empty()) break;
                    pe = pe_next;
                }
            }
            thread_stats[tid] = local;
        };

        for (unsigned t = 0; t < num_threads; ++t) {
            workers.emplace_back(dfs_worker, t);
        }
        for (auto& th : workers) th.join();

        for (const auto& st : thread_stats) {
            total_stats.divisors_visited += st.divisors_visited;
            total_stats.progressions_tested += st.progressions_tested;
            total_stats.z_candidates_sieved += st.z_candidates_sieved;
        }
        return total_stats;
    }

    // Segmented Window Search over arbitrary [D_lo, D_hi] (supports D_hi up to ~10^15!)
    SearchStats search_window(
        uint64_t D_lo,
        uint64_t D_hi,
        uint64_t Z_max,
        std::vector<Solution>& out_solutions,
        bool primitive_only = false
    ) const {
        SearchStats stats{};
        if (D_lo > D_hi || D_hi == 0) return stats;
        if (D_lo == 0) D_lo = 1;

        uint64_t sq = static_cast<uint64_t>(std::sqrt(static_cast<long double>(D_hi))) + 2;
        std::vector<bool> is_comp(sq + 1, false);
        std::vector<uint64_t> small_primes;
        for (uint64_t i = 2; i <= sq; ++i) {
            if (!is_comp[i]) {
                small_primes.push_back(i);
                if (i * i <= sq) {
                    for (uint64_t j = i * i; j <= sq; j += i) is_comp[j] = true;
                }
            }
        }

        const uint64_t len = D_hi - D_lo + 1;
        std::vector<uint64_t> rem(len);
        std::vector<std::vector<std::pair<uint64_t, int>>> factors(len);
        std::vector<bool> dead(len, false);

        for (uint64_t i = 0; i < len; ++i) {
            uint64_t d = D_lo + i;
            rem[i] = d;
            if (mod9_locked && (d % 3 == 0)) dead[i] = true;
        }

        for (uint64_t p : small_primes) {
            uint64_t first = ((D_lo + p - 1) / p) * p;
            if (mod9_locked && p == 3) {
                for (uint64_t x = first; x <= D_hi; x += p) dead[x - D_lo] = true;
                continue;
            }
            // Check if p is completely inadmissible (for p \nmid k, p == 1 mod 3)
            bool p_div_k = (k % p == 0);
            std::vector<uint64_t> base_roots;
            if (!p_div_k) {
                base_roots = cubic::cbrt_mod_prime(k, p);
                if (base_roots.empty()) {
                    for (uint64_t x = first; x <= D_hi; x += p) dead[x - D_lo] = true;
                    continue;
                }
            }
            for (uint64_t x = first; x <= D_hi; x += p) {
                uint64_t idx = x - D_lo;
                if (dead[idx]) continue;
                int e = 0;
                while (rem[idx] % p == 0) {
                    rem[idx] /= p;
                    ++e;
                }
                factors[idx].push_back({p, e});
            }
        }

        std::mutex sol_mtx;
        unsigned num_threads = std::max(1u, std::thread::hardware_concurrency());
        std::atomic<uint64_t> next_i{0};
        std::vector<SearchStats> tstats(num_threads);
        std::vector<std::thread> workers;

        auto worker = [&](unsigned tid) {
            SearchStats local{};
            while (true) {
                uint64_t start = next_i.fetch_add(256, std::memory_order_relaxed);
                if (start >= len) break;
                uint64_t end = std::min(len, start + 256);
                for (uint64_t idx = start; idx < end; ++idx) {
                    if (dead[idx]) continue;
                    uint64_t d = D_lo + idx;
                    uint64_t cur_mod = 1;
                    std::vector<uint64_t> cur_roots = {0};
                    bool ok = true;

                    auto merge_pe = [&](uint64_t p, int e) {
                        auto rts = cubic::cbrt_mod_prime(k, p);
                        if (rts.empty()) { ok = false; return; }
                        uint64_t pe = p;
                        for (int step = 2; step <= e; ++step) {
                            uint64_t pe_next = pe * p;
                            rts = cubic::lift_cbrt_prime_power(k, p, pe, pe_next, rts);
                            if (rts.empty()) { ok = false; return; }
                            pe = pe_next;
                        }
                        if (cur_mod == 1) {
                            cur_mod = pe;
                            cur_roots = std::move(rts);
                        } else {
                            uint64_t inv_m = cubic::inv_mod(cur_mod % pe, pe);
                            std::vector<uint64_t> nxt;
                            nxt.reserve(cur_roots.size() * rts.size());
                            for (uint64_t ra : cur_roots) {
                                uint64_t ra_m = ra % pe;
                                for (uint64_t rb : rts) {
                                    uint64_t diff = (rb >= ra_m) ? (rb - ra_m) : (pe - (ra_m - rb));
                                    uint64_t u = cubic::mul_mod(diff, inv_m, pe);
                                    nxt.push_back(ra + u * cur_mod);
                                }
                            }
                            cur_mod *= pe;
                            cur_roots = std::move(nxt);
                        }
                    };

                    for (auto [p, e] : factors[idx]) {
                        merge_pe(p, e);
                        if (!ok) break;
                    }
                    if (ok && rem[idx] > 1) {
                        merge_pe(rem[idx], 1);
                    }
                    if (!ok || cur_roots.empty()) continue;

                    local.divisors_visited += 1;
                    local.progressions_tested += cur_roots.size();
                    local.z_candidates_sieved += process_divisor(
                        d, cur_roots.data(), cur_roots.size(), Z_max, out_solutions, &sol_mtx, primitive_only
                    );
                }
            }
            tstats[tid] = local;
        };

        for (unsigned t = 0; t < num_threads; ++t) workers.emplace_back(worker, t);
        for (auto& th : workers) th.join();
        for (const auto& st : tstats) {
            stats.divisors_visited += st.divisors_visited;
            stats.progressions_tested += st.progressions_tested;
            stats.z_candidates_sieved += st.z_candidates_sieved;
        }
        return stats;
    }
};
