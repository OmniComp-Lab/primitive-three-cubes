#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "divisor_tree.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>

struct alignas(16) GPUProgressionJob {
    uint64_t d;
    uint64_t Z0;
    uint64_t M;
    uint64_t num_blocks64; // number of 64-step blocks to sieve (<= 65536)
    int32_t  eps;
    uint32_t flags;
};

struct alignas(16) GPUCandidateHit {
    uint64_t d;
    uint64_t Z;
    int32_t  eps;
    uint32_t pad;
};

static constexpr uint32_t HOST_METAL_PRIMES[8] = {5u, 7u, 11u, 13u, 17u, 19u, 23u, 29u};
static constexpr uint64_t HOST_METAL_QR_MASKS[8] = {
    0x13ULL,       // p=5:  0,1,4
    0x17ULL,       // p=7:  0,1,2,4
    0x23bULL,      // p=11: 0,1,3,4,5,9
    0x161bULL,     // p=13: 0,1,3,4,9,10,12
    0x1a317ULL,    // p=17: 0,1,2,4,8,9,13,15,16
    0x30af3ULL,    // p=19: 0,1,4,5,6,7,9,11,16,17
    0x5335fULL,    // p=23: 0,1,2,3,4,6,8,9,12,13,16,18
    0x13d122f3ULL  // p=29: 0,1,4,5,6,7,9,13,16,20,22,23,24,25,28
};

static NSString* const kMetalSieveShaderSrc = @R"(
#include <metal_stdlib>
using namespace metal;

struct GPUProgressionJob {
    ulong d;
    ulong Z0;
    ulong M;
    ulong num_blocks64;
    int   eps;
    uint  flags;
};

struct GPUCandidateHit {
    ulong d;
    ulong Z;
    int   eps;
    uint  pad;
};

constant uint PRIMES[8] = {5u, 7u, 11u, 13u, 17u, 19u, 23u, 29u};
constant ulong QR_MASKS[8] = {
    0x13UL,       // p=5:  0,1,4
    0x17UL,       // p=7:  0,1,2,4
    0x23bUL,      // p=11: 0,1,3,4,5,9
    0x161bUL,     // p=13: 0,1,3,4,9,10,12
    0x1a317UL,    // p=17: 0,1,2,4,8,9,13,15,16
    0x30af3UL,    // p=19: 0,1,4,5,6,7,9,11,16,17
    0x5335fUL,    // p=23: 0,1,2,3,4,6,8,9,12,13,16,18
    0x13d122f3UL  // p=29: 0,1,4,5,6,7,9,13,16,20,22,23,24,25,28
};

inline uint pow_inv_mod(uint a, uint p) {
    uint res = 1u, base = a % p, exp = p - 2u;
    while (exp > 0u) {
        if (exp & 1u) res = (res * base) % p;
        base = (base * base) % p;
        exp >>= 1u;
    }
    return res;
}

inline ulong build_mask_at_offset(
    ulong k, ulong d, int eps, ulong Z0, ulong M, uint p, ulong qrm, ulong blk_idx
) {
    if (d % p == 0UL) return ~0UL;
    uint d_mod = uint(d % p);
    uint d2_mod = (d_mod * d_mod) % p;
    uint d_inv = pow_inv_mod(d_mod, p);
    uint k_mod = uint(k % p);
    uint step = uint(M % p);
    uint m0_mod = uint(((blk_idx % p) * (64u % p)) % p);
    uint z = uint((Z0 % p + m0_mod * step) % p);

    ulong pat = 0UL;
    for (uint j = 0u; j < p; ++j) {
        uint z3 = (z * z * z) % p;
        uint zk = (eps > 0) ? ((z3 + k_mod) % p) : ((z3 + p - k_mod) % p);
        uint fourQ = (4u * zk * d_inv) % p;
        uint diff = (fourQ + p - d2_mod) % p;
        uint val = (3u * diff) % p;
        if ((qrm >> val) & 1UL) {
            pat |= (1UL << j);
        }
        z += step;
        if (z >= p) z -= p;
    }
    ulong w = pat;
    for (uint sh = p; sh < 64u; sh += p) {
        w |= (pat << sh);
    }
    return w;
}

kernel void bp_qrs_batch_kernel(
    device const GPUProgressionJob* jobs     [[buffer(0)]],
    device GPUCandidateHit*         hits     [[buffer(1)]],
    device atomic_uint*             hit_cnt  [[buffer(2)]],
    constant ulong&                 target_k [[buffer(3)]],
    constant uint&                  max_hits [[buffer(4)]],
    constant uint&                  chunks_per_job [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint job_id = gid / chunks_per_job;
    uint chunk_id = gid % chunks_per_job;

    GPUProgressionJob job = jobs[job_id];
    ulong total_blks = job.num_blocks64;
    ulong blk_start = (total_blks * chunk_id) / chunks_per_job;
    ulong blk_end   = (total_blks * (chunk_id + 1u)) / chunks_per_job;
    if (blk_start >= blk_end) return;

    ulong d = job.d;
    ulong Z0 = job.Z0;
    ulong M = job.M;
    int eps = job.eps;

    ulong p_pats[8];
    for (uint i = 0u; i < 8u; ++i) {
        p_pats[i] = build_mask_at_offset(target_k, d, eps, Z0, M, PRIMES[i], QR_MASKS[i], blk_start);
    }

    for (ulong blk = blk_start; blk < blk_end; ++blk) {
        ulong surv = p_pats[0] & p_pats[1] & p_pats[2] & p_pats[3]
                   & p_pats[4] & p_pats[5] & p_pats[6] & p_pats[7];
        if (surv != 0UL) {
            ulong m_base = blk << 6UL;
            while (surv != 0UL) {
                uint bit = uint(ctz(surv));
                surv &= (surv - 1UL);
                ulong Z = Z0 + (m_base + bit) * M;

                // Overflow-safe 64-bit secondary filter: 4*(1.66e6^3 + 1e6) < 1.83e19 < 2^64
                bool pass = true;
                if (Z <= 1660000UL && target_k < 1000000UL) {
                    ulong z3 = Z * Z * Z;
                    if (eps < 0 && z3 < target_k) pass = false;
                    else {
                        ulong num = (eps > 0) ? (z3 + target_k) : (z3 - target_k);
                        ulong Q = num / d;
                        ulong fourQ = Q << 2UL;
                        if (d < 4294967296UL && fourQ < d * d) pass = false;
                    }
                }
                if (pass) {
                    uint idx = atomic_fetch_add_explicit(hit_cnt, 1u, memory_order_relaxed);
                    if (idx < max_hits) {
                        hits[idx] = GPUCandidateHit{d, Z, eps, 0u};
                    }
                }
            }
        }
        for (uint i = 0u; i < 8u; ++i) {
            uint p = PRIMES[i];
            uint sh = 64u % p;
            ulong base_pat = p_pats[i] & ((1UL << p) - 1UL);
            ulong rot = (base_pat >> sh) | ((base_pat << (p - sh)) & ((1UL << p) - 1UL));
            ulong w = rot;
            for (uint rep = p; rep < 64u; rep += p) {
                w |= (rot << rep);
            }
            p_pats[i] = w;
        }
    }
}
)";

static bool verify_metal_qr_masks() {
    static NSString* const kExpectedTokens[8] = {
        @"0x13UL", @"0x17UL", @"0x23bUL", @"0x161bUL",
        @"0x1a317UL", @"0x30af3UL", @"0x5335fUL", @"0x13d122f3UL"
    };
    for (int idx = 0; idx < 8; ++idx) {
        uint32_t p = HOST_METAL_PRIMES[idx];
        uint64_t expected = 0ULL;
        for (uint32_t s = 0; s < p; ++s) {
            expected |= (1ULL << ((s * s) % p));
        }
        if (HOST_METAL_QR_MASKS[idx] != expected) {
            std::cerr << "[Metal FAIL] QR_MASKS[" << idx << "] mismatch for p=" << p << "\n";
            return false;
        }
        if (![kMetalSieveShaderSrc containsString:kExpectedTokens[idx]]) {
            std::cerr << "[Metal FAIL] Shader missing expected QR_MASK token for p=" << p << "\n";
            return false;
        }
    }
    return true;
}

static bool verify_solution_u256(const Solution& s) {
    auto signed_cube = [](__int128 v, int& sign_out) -> u256 {
        unsigned __int128 uv;
        if (v >= 0) {
            sign_out = +1;
            uv = static_cast<unsigned __int128>(v);
        } else {
            sign_out = -1;
            uv = static_cast<unsigned __int128>(-(v + 1)) + 1;
        }
        if (uv <= ~0ULL) return cube_u64(static_cast<uint64_t>(uv));
        u256 sq = sq128_to_u256(uv);
        uint64_t lo = static_cast<uint64_t>(uv);
        uint64_t hi = static_cast<uint64_t>(uv >> 64);
        u256 term_lo = mul_u256_u64(sq, lo);
        u256 term_hi_raw = mul_u256_u64(sq, hi);
        u256 term_hi(0, term_hi_raw.w[0], term_hi_raw.w[1], term_hi_raw.w[2]);
        return add_u256(term_lo, term_hi);
    };
    int sx = 0, sy = 0, sz = 0;
    u256 cx = signed_cube(s.x, sx);
    u256 cy = signed_cube(s.y, sy);
    u256 cz = signed_cube(s.z, sz);
    u256 sum_yz = add_u256(cy, cz);
    if (sx > 0 && sy < 0 && sz < 0) {
        return sub_u256(cx, sum_yz) == u256(static_cast<uint64_t>(s.k));
    }
    if (sx < 0 && sy > 0 && sz > 0) {
        return sub_u256(sum_yz, cx) == u256(static_cast<uint64_t>(s.k));
    }
    return false;
}

struct MetalSieveRunner {
    static constexpr uint64_t MAX_BLKS_PER_JOB  = 65536ULL;   // 4,194,304 cands (< MAX_METAL_HITS)
    static constexpr uint64_t FLUSH_QUEUED_BLKS = 4194304ULL; // 268,435,456 cands per flush
    static constexpr size_t   MAX_BATCH_JOBS    = 65536;
    static constexpr uint32_t MAX_METAL_HITS    = 8388608u;
    static constexpr uint32_t CHUNKS_PER_JOB    = 16u;

    uint64_t k;
    ThreeCubesEngine eng;
    id<MTLDevice> device;
    id<MTLComputePipelineState> pso;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> hitBuf;
    id<MTLBuffer> cntBuf;

    std::vector<GPUProgressionJob> gpu_jobs;
    uint64_t queued_blks = 0;
    uint64_t cpu_short_cands = 0;
    uint64_t gpu_total_cands = 0;
    uint64_t total_hits = 0;
    size_t   dispatched_jobs = 0;
    double   gpu_ms = 0.0;

    MetalSieveRunner(
        uint64_t target_k,
        id<MTLDevice> dev,
        id<MTLComputePipelineState> pipeline,
        id<MTLCommandQueue> cmdq
    ) : k(target_k), eng(target_k), device(dev), pso(pipeline), queue(cmdq), hitBuf(nil), cntBuf(nil) {
        gpu_jobs.reserve(MAX_BATCH_JOBS);
        if (device != nil) {
            hitBuf = [device newBufferWithLength:MAX_METAL_HITS * sizeof(GPUCandidateHit)
                                         options:MTLResourceStorageModeShared];
            cntBuf = [device newBufferWithLength:sizeof(uint32_t)
                                         options:MTLResourceStorageModeShared];
        }
    }

    void run_metal_range(const GPUProgressionJob* jobs_ptr, size_t cnt, std::vector<Solution>& solutions) {
        if (cnt == 0 || device == nil) return;
        auto t0 = std::chrono::high_resolution_clock::now();

        id<MTLBuffer> jobBuf = [device newBufferWithBytes:jobs_ptr
                                                   length:cnt * sizeof(GPUProgressionJob)
                                                  options:MTLResourceStorageModeShared];
        *static_cast<uint32_t*>([cntBuf contents]) = 0u;

        uint32_t max_hits_val = MAX_METAL_HITS;
        uint32_t chunks_val = CHUNKS_PER_JOB;

        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:jobBuf offset:0 atIndex:0];
        [enc setBuffer:hitBuf offset:0 atIndex:1];
        [enc setBuffer:cntBuf offset:0 atIndex:2];
        [enc setBytes:&k length:sizeof(uint64_t) atIndex:3];
        [enc setBytes:&max_hits_val length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&chunks_val length:sizeof(uint32_t) atIndex:5];

        NSUInteger total_threads = cnt * CHUNKS_PER_JOB;
        NSUInteger tg_size = std::min<NSUInteger>(256, pso.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(total_threads, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        uint32_t raw_hits = *static_cast<const uint32_t*>([cntBuf contents]);
        auto t1 = std::chrono::high_resolution_clock::now();
        gpu_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (raw_hits > MAX_METAL_HITS) {
            if (cnt == 1) {
                std::cerr << "[Metal FATAL] Single chunk exceeded MAX_METAL_HITS ("
                          << raw_hits << " > " << MAX_METAL_HITS << ")\n";
                std::exit(1);
            }
            size_t half = cnt / 2;
            run_metal_range(jobs_ptr, half, solutions);
            run_metal_range(jobs_ptr + half, cnt - half, solutions);
            return;
        }

        uint64_t sub_blks = 0;
        for (size_t i = 0; i < cnt; ++i) sub_blks += jobs_ptr[i].num_blocks64;
        gpu_total_cands += (sub_blks << 6ULL);
        total_hits += raw_hits;
        dispatched_jobs += cnt;

        const GPUCandidateHit* hit_ptr = static_cast<const GPUCandidateHit*>([hitBuf contents]);
        for (uint32_t i = 0; i < raw_hits; ++i) {
            check_single_Z(k, hit_ptr[i].d, hit_ptr[i].eps, hit_ptr[i].Z, eng.tables, solutions, nullptr, true);
        }
    }

    void flush_gpu(std::vector<Solution>& solutions) {
        if (gpu_jobs.empty()) {
            queued_blks = 0;
            return;
        }
        run_metal_range(gpu_jobs.data(), gpu_jobs.size(), solutions);
        gpu_jobs.clear();
        queued_blks = 0;
    }

    void route_progression(
        uint64_t d, int eps, uint64_t Z0, uint64_t M, uint64_t Z_max,
        uint64_t min_gpu_len, std::vector<Solution>& solutions
    ) {
        uint64_t N = (Z_max - Z0) / M + 1ULL;
        if (device != nil && N >= std::max<uint64_t>(64ULL, min_gpu_len)) {
            uint64_t full_blks = N >> 6ULL;
            uint64_t cur_Z0 = Z0;
            uint64_t rem_blks = full_blks;
            while (rem_blks > 0ULL) {
                uint64_t blk_chunk = std::min<uint64_t>(rem_blks, MAX_BLKS_PER_JOB);
                gpu_jobs.push_back(GPUProgressionJob{d, cur_Z0, M, blk_chunk, eps, 0u});
                queued_blks += blk_chunk;
                if (gpu_jobs.size() >= MAX_BATCH_JOBS || queued_blks >= FLUSH_QUEUED_BLKS) {
                    flush_gpu(solutions);
                }
                if (rem_blks > blk_chunk) cur_Z0 += (blk_chunk << 6ULL) * M;
                rem_blks -= blk_chunk;
            }
            for (uint64_t m = (full_blks << 6ULL); m < N; ++m) {
                check_single_Z(k, d, eps, Z0 + m * M, eng.tables, solutions, nullptr, true);
                ++cpu_short_cands;
            }
        } else {
            cpu_short_cands += sieve_progression_bp_qrs(k, d, eps, Z0, M, Z_max, eng.tables, solutions, nullptr, true);
        }
    }

    void collect_divisor(
        uint64_t d, const std::vector<uint64_t>& roots, uint64_t Z_max,
        uint64_t min_gpu_len, std::vector<Solution>& solutions
    ) {
        if (roots.empty()) return;
        uint64_t Z_min = (d > 100ULL) ? static_cast<uint64_t>(static_cast<long double>(d) * 3.8473L) : 1ULL;
        if (Z_min > Z_max) return;

        if (eng.mod9_locked) {
            if (d % 3ULL == 0ULL) return;
            uint64_t d3 = d % 3ULL;
            int eps = (eng.delta_mod9 == 1) ? ((d3 == 1ULL) ? -1 : +1) : ((d3 == 1ULL) ? +1 : -1);

            int64_t d27 = static_cast<int64_t>(d % 27ULL);
            int64_t num27 = (6 * ((d27 * d27 * d27) % 27) - eps * static_cast<int64_t>(k % 27ULL)) % 27;
            if (num27 < 0) num27 += 27;
            uint64_t z_mod9 = (3ULL * (static_cast<uint64_t>(num27 / 9) % 3ULL) + (d % 9ULL)) % 9ULL;
            static constexpr uint64_t INV_MOD9[9] = {0, 1, 5, 0, 7, 2, 0, 4, 8};
            uint64_t inv_d9 = INV_MOD9[d % 9ULL];

            unsigned __int128 M128 = static_cast<unsigned __int128>(d) * 9ULL;
            bool odd_d = ((d & 1ULL) != 0ULL);
            if (odd_d) M128 <<= 1;
            uint64_t target_parity = (k + 1ULL) & 1ULL;

            for (uint64_t r : roots) {
                uint64_t rd = (eps > 0) ? ((r == 0ULL) ? 0ULL : (d - r)) : r;
                uint64_t u = ((z_mod9 + 9ULL - (rd % 9ULL)) * inv_d9) % 9ULL;
                unsigned __int128 Z_base = static_cast<unsigned __int128>(rd) + static_cast<unsigned __int128>(u) * d;
                if (odd_d && (static_cast<uint64_t>(Z_base & 1ULL) != target_parity)) {
                    Z_base += static_cast<unsigned __int128>(d) * 9ULL;
                }
                if (Z_base < Z_min) {
                    if (M128 > Z_max) continue;
                    unsigned __int128 jmp = (Z_min - Z_base + M128 - 1ULL) / M128;
                    Z_base += jmp * M128;
                }
                if (Z_base > Z_max) continue;
                uint64_t Z0 = static_cast<uint64_t>(Z_base);
                if (M128 > Z_max - Z0) {
                    check_single_Z(k, d, eps, Z0, eng.tables, solutions, nullptr, true);
                    ++cpu_short_cands;
                } else {
                    route_progression(d, eps, Z0, static_cast<uint64_t>(M128), Z_max, min_gpu_len, solutions);
                }
            }
        } else {
            bool odd_d = ((d & 1ULL) != 0ULL);
            unsigned __int128 M128 = odd_d ? (static_cast<unsigned __int128>(d) << 1) : static_cast<unsigned __int128>(d);
            uint64_t target_parity = (k + 1ULL) & 1ULL;

            for (int eps : {-1, +1}) {
                for (uint64_t r : roots) {
                    uint64_t rd = (eps > 0) ? ((r == 0ULL) ? 0ULL : (d - r)) : r;
                    unsigned __int128 Z_base = rd;
                    if (odd_d && (static_cast<uint64_t>(Z_base & 1ULL) != target_parity)) {
                        Z_base += d;
                    }
                    if (Z_base < Z_min) {
                        if (M128 > Z_max) continue;
                        unsigned __int128 jmp = (Z_min - Z_base + M128 - 1ULL) / M128;
                        Z_base += jmp * M128;
                    }
                    if (Z_base > Z_max) continue;
                    uint64_t Z0 = static_cast<uint64_t>(Z_base);
                    if (M128 > Z_max - Z0) {
                        check_single_Z(k, d, eps, Z0, eng.tables, solutions, nullptr, true);
                        ++cpu_short_cands;
                    } else {
                        route_progression(d, eps, Z0, static_cast<uint64_t>(M128), Z_max, min_gpu_len, solutions);
                    }
                }
            }
        }
    }

    void run_window_around(uint64_t D_lo, uint64_t D_hi, uint64_t Z_max, uint64_t min_gpu_len, std::vector<Solution>& solutions) {
        if (D_lo == 0ULL) D_lo = 1ULL;
        for (uint64_t d = D_lo; d <= D_hi; ++d) {
            if (eng.mod9_locked && (d % 3ULL == 0ULL)) continue;
            uint64_t tmp = d, cur_m = 1ULL;
            std::vector<uint64_t> rts = {0ULL};
            bool ok = true;
            for (uint64_t p = 2ULL; p * p <= tmp; ++p) {
                if (tmp % p == 0ULL) {
                    int e = 0;
                    while (tmp % p == 0ULL) { tmp /= p; ++e; }
                    auto pr = cubic::cbrt_mod_prime(k, p);
                    if (pr.empty()) { ok = false; break; }
                    uint64_t pe = p;
                    for (int s = 2; s <= e; ++s) {
                        pr = cubic::lift_cbrt_prime_power(k, p, pe, pe * p, pr);
                        if (pr.empty()) { ok = false; break; }
                        pe *= p;
                    }
                    if (!ok) break;
                    uint64_t inv_m = cubic::inv_mod(cur_m % pe, pe);
                    std::vector<uint64_t> nxt;
                    nxt.reserve(rts.size() * pr.size());
                    for (uint64_t ra : rts) {
                        uint64_t ra_m = ra % pe;
                        for (uint64_t rb : pr) {
                            uint64_t diff = (rb >= ra_m) ? (rb - ra_m) : (pe - (ra_m - rb));
                            nxt.push_back(ra + cubic::mul_mod(diff, inv_m, pe) * cur_m);
                        }
                    }
                    cur_m *= pe;
                    rts = std::move(nxt);
                }
            }
            if (ok && tmp > 1ULL) {
                auto pr = cubic::cbrt_mod_prime(k, tmp);
                if (pr.empty()) ok = false;
                else {
                    uint64_t inv_m = cubic::inv_mod(cur_m % tmp, tmp);
                    std::vector<uint64_t> nxt;
                    nxt.reserve(rts.size() * pr.size());
                    for (uint64_t ra : rts) {
                        uint64_t ra_m = ra % tmp;
                        for (uint64_t rb : pr) {
                            uint64_t diff = (rb >= ra_m) ? (rb - ra_m) : (tmp - (ra_m - rb));
                            nxt.push_back(ra + cubic::mul_mod(diff, inv_m, tmp) * cur_m);
                        }
                    }
                    cur_m *= tmp;
                    rts = std::move(nxt);
                }
            }
            if (ok && !rts.empty()) {
                collect_divisor(d, rts, Z_max, min_gpu_len, solutions);
            }
        }
        flush_gpu(solutions);
    }
};

static int run_metal_self_test(id<MTLDevice> device, id<MTLComputePipelineState> pso, id<MTLCommandQueue> queue) {
    std::cout << "=== [Metal] Unit & Landmark Verification (--test) ===\n";
    if (!verify_metal_qr_masks()) return 1;
    std::cout << "  PASS: All 8 Metal QR_MASKS (primes 5..29) verified against exact residue squares!\n";

    struct MetalLandmark {
        uint64_t k;
        uint64_t d;
        uint64_t Z_max;
        const char* label;
    };
    // Z_max chosen >= Z_sol + 64*M so every landmark solution lies strictly inside full 64-step Metal GPU blocks!
    const std::vector<MetalLandmark> cases = {
        {3,   1ULL,             10000ULL,               "k=3 Mordell small (64-bit GPU filter)"},
        {30,  1534415ULL,       5000000000ULL,          "k=30 Beck-Pine-Tarrant"},
        {74,  1200186858158ULL, 160000000000000ULL,     "k=74 Huisman (!mod9_locked branch)"},
        {192, 301038131336ULL,  400000000000000ULL,     "k=192 non-cube-free primitive"},
        {3,   108398887211ULL,  472900000000000000ULL,  "k=3 #3 Booker-Sutherland (21-digit u256)"}
    };

    for (const auto& tc : cases) {
        MetalSieveRunner runner(tc.k, device, pso, queue);
        std::vector<Solution> sols;
        uint64_t win_lo = (tc.d > 5ULL) ? (tc.d - 5ULL) : 1ULL;
        uint64_t win_hi = tc.d + 5ULL;
        runner.run_window_around(win_lo, win_hi, tc.Z_max, 64ULL, sols);

        if (sols.empty()) {
            std::cerr << "  [Metal FAIL] Missed landmark solution for " << tc.label << "\n";
            return 1;
        }
        if (device != nil && runner.gpu_total_cands == 0ULL) {
            std::cerr << "  [Metal FAIL] Expected GPU dispatch on " << tc.label << "\n";
            return 1;
        }
        for (const auto& s : sols) {
            if (!verify_solution_u256(s)) {
                std::cerr << "  [Metal FAIL] Invalid u256 cube check on " << tc.label << "\n";
                return 1;
            }
        }
        std::cout << "  PASS: " << tc.label << " (gpu_cands=" << runner.gpu_total_cands
                  << ", cpu_cands=" << runner.cpu_short_cands << ")\n";
    }

    if (device == nil) {
        std::cout << "  NOTE: Metal GPU device unavailable in headless sandbox; verified QR_MASKS and host progression logic (exit 0).\n\n";
    } else {
        std::cout << "  PASS: All 5 landmarks recovered via live Metal GPU kernel!\n\n";
    }
    return 0;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (!verify_metal_qr_masks()) return 1;
        const bool test_mode = (argc >= 2 && std::strcmp(argv[1], "--test") == 0);

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLComputePipelineState> pso = nil;
        id<MTLCommandQueue> queue = nil;

        if (device != nil) {
            NSError* err = nil;
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            opts.mathMode = MTLMathModeFast;
            id<MTLLibrary> lib = [device newLibraryWithSource:kMetalSieveShaderSrc options:opts error:&err];
            if (!lib) {
                std::cerr << "[Metal] Shader compilation failed: " << [[err localizedDescription] UTF8String] << "\n";
                return 1;
            }
            id<MTLFunction> fn = [lib newFunctionWithName:@"bp_qrs_batch_kernel"];
            pso = [device newComputePipelineStateWithFunction:fn error:&err];
            if (!pso) {
                std::cerr << "[Metal] Pipeline creation failed: " << [[err localizedDescription] UTF8String] << "\n";
                return 1;
            }
            queue = [device newCommandQueue];
        }

        if (test_mode) {
            return run_metal_self_test(device, pso, queue);
        }

        if (device == nil) {
            std::cerr << "[Metal] GPU device unavailable in restricted sandbox; run natively/unsandboxed to engage Apple GPU.\n";
            return 2;
        }

        uint64_t k = (argc >= 2) ? std::stoull(argv[1]) : 375ULL;
        uint64_t D_max = (argc >= 3) ? std::stoull(argv[2]) : 50000ULL;
        uint64_t Z_max = (argc >= 4) ? std::stoull(argv[3]) : 200000000000ULL;

        std::cout << "=== Apple Silicon Heterogeneous Metal + CPU Sieve ===\n"
                  << "  GPU Device: " << [[device name] UTF8String]
                  << " | Unified Memory: " << ([device hasUnifiedMemory] ? "YES (Zero-Copy)" : "NO") << "\n";

        auto t0 = std::chrono::high_resolution_clock::now();
        MetalSieveRunner runner(k, device, pso, queue);
        auto primes = runner.eng.build_admissible_primes(D_max, false);
        std::vector<Solution> solutions;

        if (D_max >= 1ULL) {
            runner.collect_divisor(1ULL, {0ULL}, Z_max, 4096ULL, solutions);
        }
        auto dfs = [&](auto& self, size_t start_idx, uint64_t d_cur, const std::vector<uint64_t>& r_cur) -> void {
            for (size_t idx = start_idx; idx < primes.size(); ++idx) {
                uint64_t p = primes[idx].p;
                if (d_cur > D_max / p) break;
                uint64_t pe = p;
                std::vector<uint64_t> pe_roots(primes[idx].roots, primes[idx].roots + primes[idx].num_roots);
                while (true) {
                    uint64_t d_next = d_cur * pe;
                    uint64_t inv_d = cubic::inv_mod(d_cur % pe, pe);
                    std::vector<uint64_t> combined;
                    combined.reserve(r_cur.size() * pe_roots.size());
                    for (uint64_t ra : r_cur) {
                        uint64_t ra_m = ra % pe;
                        for (uint64_t rb : pe_roots) {
                            uint64_t diff = (rb >= ra_m) ? (rb - ra_m) : (pe - (ra_m - rb));
                            combined.push_back(ra + cubic::mul_mod(diff, inv_d, pe) * d_cur);
                        }
                    }
                    runner.collect_divisor(d_next, combined, Z_max, 4096ULL, solutions);
                    if (idx + 1 < primes.size() && d_next <= D_max / primes[idx + 1].p) {
                        self(self, idx + 1, d_next, combined);
                    }
                    if (pe > (D_max / d_cur) / p) break;
                    uint64_t pe_next = pe * p;
                    pe_roots = cubic::lift_cbrt_prime_power(k, p, pe, pe_next, pe_roots);
                    if (pe_roots.empty()) break;
                    pe = pe_next;
                }
            }
        };
        dfs(dfs, 0, 1ULL, {0ULL});
        runner.flush_gpu(solutions);

        auto t_end = std::chrono::high_resolution_clock::now();
        double tot_s = std::chrono::duration<double>(t_end - t0).count();
        double gpu_rate = (runner.gpu_ms > 0.0) ? (runner.gpu_total_cands / (runner.gpu_ms / 1000.0) / 1e9) : 0.0;

        std::cout << std::fixed << std::setprecision(2)
                  << "  GPU Jobs Dispatched:    " << runner.dispatched_jobs << " chunks\n"
                  << "  GPU Z-Candidates Sieved:" << runner.gpu_total_cands << " in " << runner.gpu_ms << " ms ("
                  << gpu_rate << " Gcand/s on Metal GPU)\n"
                  << "  GPU Sieve Survivors:    " << runner.total_hits << " ("
                  << std::setprecision(4) << (100.0 * runner.total_hits / std::max<uint64_t>(1ULL, runner.gpu_total_cands))
                  << "% passed 8-prime GPU filter -> verified in u256)\n"
                  << "  CPU Short-Tail Cands:   " << runner.cpu_short_cands << "\n"
                  << "  Total Heterogeneous Run:" << std::setprecision(3) << tot_s << " s | Solutions found: "
                  << solutions.size() << "\n";
        for (const auto& s : solutions) {
            std::cout << "  [HIT k=" << s.k << "] " << to_string_i128(s.x) << "^3 + ("
                      << to_string_i128(s.y) << ")^3 + (" << to_string_i128(s.z) << ")^3 = " << s.k << "\n";
        }
        return 0;
    }
}
