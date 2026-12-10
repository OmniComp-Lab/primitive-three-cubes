// Full-GPU Turbo Engine v3:
//   1. GPU Batch Divisionless 64-bit Montgomery Cube-Root Solver (cuda_batch_cbrt_kernel)
//   2. Zero-Tail Warp-Per-Chunk 12+6 Prime Bit-Parallel Sieve (cuda_bp_qrs_warp_kernel, N > 64)
//   3. Early-Exit 1-Thread-Per-Progression Register Sieve (cuda_short_sieve_kernel, 2 <= N <= 64)
// Optimized for NVIDIA Ampere (A10 / sm_86)

#include "divisor_tree.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <vector>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::cerr << "[CUDA ERROR] " << cudaGetErrorString(err__)                    \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";                  \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

struct alignas(16) CudaProgressionJob {
    unsigned long long d;
    unsigned long long Z0;
    unsigned long long M;
    unsigned int       total_len; // Exact candidate count N >= 1 (zero CPU tail!)
    int                eps;
};

struct alignas(16) CudaCandidateHit {
    unsigned long long d;
    unsigned long long Z;
    int                eps;
    unsigned int       pad;
};

struct alignas(32) GpuPrimeRoots {
    unsigned long long r[3];
    unsigned int       n_roots;
    unsigned int       pad;
};

__constant__ unsigned int c_PRIMES12[12] = {5u, 7u, 11u, 13u, 17u, 19u, 23u, 29u, 31u, 37u, 41u, 43u};
__constant__ unsigned int c_OFFSETS12[12] = {0u, 5u, 12u, 23u, 36u, 53u, 72u, 95u, 124u, 155u, 192u, 233u};
__constant__ unsigned long long c_QR12[12];
__constant__ unsigned int c_SEC_PRIMES[6] = {47u, 53u, 59u, 61u, 67u, 71u};

__device__ __forceinline__ unsigned int dev_pow_inv_mod(unsigned int a, unsigned int p) {
    unsigned int res = 1u, base = a % p, exp = p - 2u;
    while (exp > 0u) {
        if (exp & 1u) res = (res * base) % p;
        base = (base * base) % p;
        exp >>= 1u;
    }
    return res;
}

__device__ __forceinline__ bool dev_is_qr_prime(unsigned int val, unsigned int p) {
    if (val == 0u) return true;
    unsigned int res = 1u, base = val, exp = (p - 1u) >> 1u;
    while (exp > 0u) {
        if (exp & 1u) res = (res * base) % p;
        base = (base * base) % p;
        exp >>= 1u;
    }
    return res == 1u;
}

// Kernel 1: Batch Montgomery Modular Cube-Root Solver for large prime cofactors q > sqrt(D_end)
__global__ void cuda_batch_cbrt_kernel(
    const unsigned long long* __restrict__ primes_in,
    unsigned int num_primes,
    unsigned long long target_k,
    GpuPrimeRoots* __restrict__ roots_out
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_primes) return;

    uint64_t q = primes_in[idx];
    uint64_t rbuf[3]{0ULL, 0ULL, 0ULL};
    size_t nr = cubic::cbrt_mod_prime_arr(target_k, q, rbuf);

    GpuPrimeRoots out{};
    out.r[0] = rbuf[0];
    out.r[1] = rbuf[1];
    out.r[2] = rbuf[2];
    out.n_roots = static_cast<unsigned int>(nr);
    out.pad = 0u;
    roots_out[idx] = out;
}

// Kernel 2: Early-Exit 1-Thread-Per-Job Register Sieve for short progressions (2 <= N <= 64)
__global__ void cuda_short_sieve_kernel(
    const CudaProgressionJob* __restrict__ jobs,
    unsigned int num_jobs,
    unsigned long long target_k,
    CudaCandidateHit* __restrict__ hits,
    unsigned int* __restrict__ hit_cnt,
    unsigned int max_hits
) {
    unsigned int job_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (job_idx >= num_jobs) return;

    const CudaProgressionJob job = jobs[job_idx];
    const unsigned long long d  = job.d;
    const unsigned long long Z0 = job.Z0;
    const unsigned long long M  = job.M;
    const unsigned int N        = job.total_len;
    const int eps               = job.eps;

    unsigned long long surv = (N >= 64u) ? ~0ULL : ((1ULL << N) - 1ULL);

    #pragma unroll
    for (int pi = 0; pi < 12; ++pi) {
        const unsigned int L = c_PRIMES12[pi];
        if (d % L != 0ULL) {
            const unsigned int d_mod  = static_cast<unsigned int>(d % L);
            const unsigned int d2_mod = (d_mod * d_mod) % L;
            const unsigned int d_inv  = dev_pow_inv_mod(d_mod, L);
            const unsigned int k_mod  = static_cast<unsigned int>(target_k % L);
            const unsigned int step   = static_cast<unsigned int>(M % L);
            const unsigned long long qrm = c_QR12[pi];

            unsigned int z = static_cast<unsigned int>(Z0 % L);
            unsigned int lim = (N < L) ? N : L;
            unsigned long long pat = 0ULL;
            for (unsigned int j = 0u; j < lim; ++j) {
                unsigned int z3 = (z * z * z) % L;
                unsigned int zk = (eps > 0) ? ((z3 + k_mod) % L) : ((z3 + L - k_mod) % L);
                unsigned int fourQ = (4u * zk * d_inv) % L;
                unsigned int diff = (fourQ + L - d2_mod) % L;
                unsigned int val = (3u * diff) % L;
                if ((qrm >> val) & 1ULL) pat |= (1ULL << j);
                z += step;
                if (z >= L) z -= L;
            }
            unsigned long long w0 = pat;
            if (N > L) {
                for (unsigned int sh = L; sh < N; sh += L) w0 |= (pat << sh);
            }
            surv &= w0;
            if (surv == 0ULL) return;
        }
    }

    while (surv != 0ULL) {
        unsigned int bit = static_cast<unsigned int>(__ffsll(static_cast<long long>(surv)) - 1);
        surv &= (surv - 1ULL);
        unsigned long long Z = Z0 + static_cast<unsigned long long>(bit) * M;

        bool pass = true;
        #pragma unroll
        for (int sp = 0; sp < 6; ++sp) {
            unsigned int P = c_SEC_PRIMES[sp];
            if (d % P != 0ULL) {
                unsigned int z_m = static_cast<unsigned int>(Z % P);
                unsigned int z3  = (z_m * z_m * z_m) % P;
                unsigned int k_m = static_cast<unsigned int>(target_k % P);
                unsigned int zk  = (eps > 0) ? ((z3 + k_m) % P) : ((z3 + P - k_m) % P);
                unsigned int d_m = static_cast<unsigned int>(d % P);
                unsigned int fq  = (4u * zk * dev_pow_inv_mod(d_m, P)) % P;
                unsigned int df  = (fq + P - ((d_m * d_m) % P)) % P;
                unsigned int val = (3u * df) % P;
                if (!dev_is_qr_prime(val, P)) {
                    pass = false;
                    break;
                }
            }
        }
        if (pass) {
            unsigned int out_i = atomicAdd(hit_cnt, 1u);
            if (out_i < max_hits) {
                hits[out_i] = CudaCandidateHit{d, Z, eps, 0u};
            }
        }
    }
}

constexpr int WARPS_PER_BLK = 4;
constexpr int THREADS_PER_BLK = WARPS_PER_BLK * 32;
constexpr int TBL_WORDS_PER_WARP = 276;

// Kernel 3: Warp-Per-Progression Shared-Memory Bit-Parallel Sieve with Exact Tail Mask (N > 64)
__global__ __launch_bounds__(THREADS_PER_BLK, 6)
void cuda_bp_qrs_warp_kernel(
    const CudaProgressionJob* __restrict__ jobs,
    unsigned int num_jobs,
    unsigned long long target_k,
    CudaCandidateHit* __restrict__ hits,
    unsigned int* __restrict__ hit_cnt,
    unsigned int max_hits
) {
    __shared__ unsigned long long s_tbl[WARPS_PER_BLK][TBL_WORDS_PER_WARP];

    const unsigned int warp_id = threadIdx.x >> 5u;
    const unsigned int lane    = threadIdx.x & 31u;
    const unsigned int job_idx = blockIdx.x * WARPS_PER_BLK + warp_id;
    if (job_idx >= num_jobs) return;

    const CudaProgressionJob job = jobs[job_idx];
    const unsigned long long d  = job.d;
    const unsigned long long Z0 = job.Z0;
    const unsigned long long M  = job.M;
    const unsigned int total_len = job.total_len;
    const unsigned int n_blks    = (total_len + 63u) >> 6u;
    const unsigned int tail_bits = total_len & 63u;
    const unsigned long long tail_mask = (tail_bits == 0u) ? ~0ULL : ((1ULL << tail_bits) - 1ULL);
    const int eps               = job.eps;

    unsigned long long* w_tbl = s_tbl[warp_id];

    if (lane < 12u) {
        const unsigned int L = c_PRIMES12[lane];
        unsigned long long* out = w_tbl + c_OFFSETS12[lane];
        if (d % L == 0ULL) {
            for (unsigned int i = 0u; i < L; ++i) out[i] = ~0ULL;
        } else {
            const unsigned int d_mod  = static_cast<unsigned int>(d % L);
            const unsigned int d2_mod = (d_mod * d_mod) % L;
            const unsigned int d_inv  = dev_pow_inv_mod(d_mod, L);
            const unsigned int k_mod  = static_cast<unsigned int>(target_k % L);
            const unsigned int step   = static_cast<unsigned int>(M % L);
            const unsigned long long qrm = c_QR12[lane];

            unsigned int z = static_cast<unsigned int>(Z0 % L);
            unsigned long long pat = 0ULL;
            for (unsigned int j = 0u; j < L; ++j) {
                unsigned int z3 = (z * z * z) % L;
                unsigned int zk = (eps > 0) ? ((z3 + k_mod) % L) : ((z3 + L - k_mod) % L);
                unsigned int fourQ = (4u * zk * d_inv) % L;
                unsigned int diff = (fourQ + L - d2_mod) % L;
                unsigned int val = (3u * diff) % L;
                if ((qrm >> val) & 1ULL) pat |= (1ULL << j);
                z += step;
                if (z >= L) z -= L;
            }
            unsigned long long w0 = pat;
            for (unsigned int sh = L; sh < 64u; sh += L) w0 |= (pat << sh);
            out[0] = w0;
            for (unsigned int r = 1u; r < L; ++r) {
                unsigned int bit63_idx = (r + 63u) % L;
                unsigned long long top_bit = ((pat >> bit63_idx) & 1ULL) << 63u;
                out[r] = (out[r - 1u] >> 1u) | top_bit;
            }
        }
    }
    __syncwarp();

    const unsigned long long* t5  = w_tbl + 0;
    const unsigned long long* t7  = w_tbl + 5;
    const unsigned long long* t11 = w_tbl + 12;
    const unsigned long long* t13 = w_tbl + 23;
    const unsigned long long* t17 = w_tbl + 36;
    const unsigned long long* t19 = w_tbl + 53;
    const unsigned long long* t23 = w_tbl + 72;
    const unsigned long long* t29 = w_tbl + 95;
    const unsigned long long* t31 = w_tbl + 124;
    const unsigned long long* t37 = w_tbl + 155;
    const unsigned long long* t41 = w_tbl + 192;
    const unsigned long long* t43 = w_tbl + 233;

    unsigned int r5  = (lane * 4u)  % 5u;
    unsigned int r7  = (lane * 1u)  % 7u;
    unsigned int r11 = (lane * 9u)  % 11u;
    unsigned int r13 = (lane * 12u) % 13u;
    unsigned int r17 = (lane * 13u) % 17u;
    unsigned int r19 = (lane * 7u)  % 19u;
    unsigned int r23 = (lane * 18u) % 23u;
    unsigned int r29 = (lane * 6u)  % 29u;
    unsigned int r31 = (lane * 2u)  % 31u;
    unsigned int r37 = (lane * 27u) % 37u;
    unsigned int r41 = (lane * 23u) % 41u;
    unsigned int r43 = (lane * 21u) % 43u;

    for (unsigned int blk = lane; blk < n_blks; blk += 32u) {
        unsigned long long surv = t5[r5]   & t7[r7]   & t11[r11] & t13[r13]
                                & t17[r17] & t19[r19] & t23[r23] & t29[r29]
                                & t31[r31] & t37[r37] & t41[r41] & t43[r43];
        if (blk + 1u == n_blks) surv &= tail_mask;

        if (surv != 0ULL) {
            unsigned long long m_base = static_cast<unsigned long long>(blk) << 6ULL;
            while (surv != 0ULL) {
                unsigned int bit = static_cast<unsigned int>(__ffsll(static_cast<long long>(surv)) - 1);
                surv &= (surv - 1ULL);
                unsigned long long Z = Z0 + (m_base + bit) * M;

                bool pass = true;
                #pragma unroll
                for (int sp = 0; sp < 6; ++sp) {
                    unsigned int P = c_SEC_PRIMES[sp];
                    if (d % P != 0ULL) {
                        unsigned int z_m = static_cast<unsigned int>(Z % P);
                        unsigned int z3  = (z_m * z_m * z_m) % P;
                        unsigned int k_m = static_cast<unsigned int>(target_k % P);
                        unsigned int zk  = (eps > 0) ? ((z3 + k_m) % P) : ((z3 + P - k_m) % P);
                        unsigned int d_m = static_cast<unsigned int>(d % P);
                        unsigned int fq  = (4u * zk * dev_pow_inv_mod(d_m, P)) % P;
                        unsigned int df  = (fq + P - ((d_m * d_m) % P)) % P;
                        unsigned int val = (3u * df) % P;
                        if (!dev_is_qr_prime(val, P)) {
                            pass = false;
                            break;
                        }
                    }
                }
                if (pass) {
                    unsigned int out_i = atomicAdd(hit_cnt, 1u);
                    if (out_i < max_hits) {
                        hits[out_i] = CudaCandidateHit{d, Z, eps, 0u};
                    }
                }
            }
        }

        r5  += 3u;  if (r5  >= 5u)  r5  -= 5u;
        r7  += 4u;  if (r7  >= 7u)  r7  -= 7u;
        r11 += 2u;  if (r11 >= 11u) r11 -= 11u;
        r13 += 7u;  if (r13 >= 13u) r13 -= 13u;
        r17 += 8u;  if (r17 >= 17u) r17 -= 17u;
        r19 += 15u; if (r19 >= 19u) r19 -= 19u;
        r23 += 1u;  if (r23 >= 23u) r23 -= 23u;
        r29 += 18u; if (r29 >= 29u) r29 -= 29u;
        r31 += 2u;  if (r31 >= 31u) r31 -= 31u;
        r37 += 13u; if (r37 >= 37u) r37 -= 37u;
        r41 += 39u; if (r41 >= 41u) r41 -= 41u;
        r43 += 27u; if (r43 >= 43u) r43 -= 43u;
    }
}

class CudaBatchSieve {
public:
    static constexpr size_t BATCH_JOBS = 524288;
    static constexpr unsigned int MAX_HITS = 8388608;
    static constexpr uint64_t MAX_LEN_PER_JOB = 4194304; // 65536 * 64 (< MAX_HITS)
    static constexpr uint64_t MAX_LONG_CANDS_PER_LAUNCH = 16000000000ULL;
    static constexpr size_t MAX_CBRT_BATCH = 2097152;    // up to 2M cofactors per GPU batch

    uint64_t k;
    ThreeCubesEngine cpu_eng;
    CudaProgressionJob* d_jobs = nullptr;
    CudaCandidateHit*   d_hits = nullptr;
    unsigned int*       d_hit_cnt = nullptr;
    unsigned long long* d_cbrt_in = nullptr;
    GpuPrimeRoots*      d_cbrt_out = nullptr;

    std::vector<CudaProgressionJob> h_long_jobs;
    std::vector<CudaProgressionJob> h_short_jobs;
    std::vector<CudaCandidateHit>   h_hits;
    std::vector<unsigned long long> h_cbrt_in;
    std::vector<GpuPrimeRoots>      h_cbrt_out;

    uint64_t queued_long_cands = 0;
    uint64_t gpu_cands_sieved = 0;
    uint64_t cpu_cands_sieved = 0;
    uint64_t gpu_flushes = 0;
    double   gpu_kernel_sec = 0.0;

    explicit CudaBatchSieve(uint64_t target_k, int gpu_id = 0)
        : k(target_k), cpu_eng(target_k) {
        CUDA_CHECK(cudaSetDevice(gpu_id));
        unsigned long long h_qr12[12]{};
        constexpr unsigned int P12[12] = {5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43};
        for (int i = 0; i < 12; ++i) {
            unsigned int p = P12[i];
            unsigned long long m = 0ULL;
            for (unsigned int s = 0; s < p; ++s) m |= (1ULL << ((s * s) % p));
            h_qr12[i] = m;
        }
        CUDA_CHECK(cudaMemcpyToSymbol(c_QR12, h_qr12, sizeof(h_qr12)));
        CUDA_CHECK(cudaMalloc(&d_jobs, BATCH_JOBS * sizeof(CudaProgressionJob)));
        CUDA_CHECK(cudaMalloc(&d_hits, MAX_HITS * sizeof(CudaCandidateHit)));
        CUDA_CHECK(cudaMalloc(&d_hit_cnt, sizeof(unsigned int)));
        CUDA_CHECK(cudaMalloc(&d_cbrt_in, MAX_CBRT_BATCH * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_cbrt_out, MAX_CBRT_BATCH * sizeof(GpuPrimeRoots)));

        h_long_jobs.reserve(BATCH_JOBS);
        h_short_jobs.reserve(BATCH_JOBS);
        h_hits.resize(MAX_HITS);
        h_cbrt_in.reserve(MAX_CBRT_BATCH);
        h_cbrt_out.resize(MAX_CBRT_BATCH);
    }

    ~CudaBatchSieve() {
        if (d_jobs) cudaFree(d_jobs);
        if (d_hits) cudaFree(d_hits);
        if (d_hit_cnt) cudaFree(d_hit_cnt);
        if (d_cbrt_in) cudaFree(d_cbrt_in);
        if (d_cbrt_out) cudaFree(d_cbrt_out);
    }

    void run_long_range(
        const CudaProgressionJob* jobs_ptr, size_t count,
        std::vector<Solution>& out_sols, bool primitive_only
    ) {
        if (count == 0) return;
        auto t0 = std::chrono::high_resolution_clock::now();

        unsigned int n_jobs = static_cast<unsigned int>(count);
        CUDA_CHECK(cudaMemcpy(d_jobs, jobs_ptr, count * sizeof(CudaProgressionJob), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_hit_cnt, 0, sizeof(unsigned int)));

        unsigned int grid = (n_jobs + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
        cuda_bp_qrs_warp_kernel<<<grid, THREADS_PER_BLK>>>(
            d_jobs, n_jobs, k, d_hits, d_hit_cnt, MAX_HITS
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        unsigned int hit_count = 0;
        CUDA_CHECK(cudaMemcpy(&hit_count, d_hit_cnt, sizeof(unsigned int), cudaMemcpyDeviceToHost));
        auto t1 = std::chrono::high_resolution_clock::now();
        gpu_kernel_sec += std::chrono::duration<double>(t1 - t0).count();
        ++gpu_flushes;

        if (hit_count > MAX_HITS) {
            if (count == 1) {
                std::cerr << "[CUDA FATAL] Single long-progression chunk exceeded MAX_HITS ("
                          << hit_count << " > " << MAX_HITS << ")\n";
                std::exit(1);
            }
            size_t half = count / 2;
            run_long_range(jobs_ptr, half, out_sols, primitive_only);
            run_long_range(jobs_ptr + half, count - half, out_sols, primitive_only);
            return;
        }

        uint64_t sub_cands = 0;
        for (size_t i = 0; i < count; ++i) sub_cands += jobs_ptr[i].total_len;
        gpu_cands_sieved += sub_cands;

        if (hit_count > 0) {
            CUDA_CHECK(cudaMemcpy(h_hits.data(), d_hits, hit_count * sizeof(CudaCandidateHit), cudaMemcpyDeviceToHost));
            for (unsigned int i = 0; i < hit_count; ++i) {
                check_single_Z(k, h_hits[i].d, h_hits[i].eps, h_hits[i].Z, cpu_eng.tables, out_sols, nullptr, primitive_only);
            }
        }
    }

    void flush_long_gpu(std::vector<Solution>& out_sols, bool primitive_only) {
        if (h_long_jobs.empty()) {
            queued_long_cands = 0;
            return;
        }
        run_long_range(h_long_jobs.data(), h_long_jobs.size(), out_sols, primitive_only);
        h_long_jobs.clear();
        queued_long_cands = 0;
    }

    void run_short_range(
        const CudaProgressionJob* jobs_ptr, size_t count,
        std::vector<Solution>& out_sols, bool primitive_only
    ) {
        if (count == 0) return;
        auto t0 = std::chrono::high_resolution_clock::now();

        unsigned int n_jobs = static_cast<unsigned int>(count);
        CUDA_CHECK(cudaMemcpy(d_jobs, jobs_ptr, count * sizeof(CudaProgressionJob), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_hit_cnt, 0, sizeof(unsigned int)));

        unsigned int grid = (n_jobs + 255u) / 256u;
        cuda_short_sieve_kernel<<<grid, 256>>>(
            d_jobs, n_jobs, k, d_hits, d_hit_cnt, MAX_HITS
        );
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        unsigned int hit_count = 0;
        CUDA_CHECK(cudaMemcpy(&hit_count, d_hit_cnt, sizeof(unsigned int), cudaMemcpyDeviceToHost));
        auto t1 = std::chrono::high_resolution_clock::now();
        gpu_kernel_sec += std::chrono::duration<double>(t1 - t0).count();
        ++gpu_flushes;

        if (hit_count > MAX_HITS) {
            if (count == 1) {
                std::cerr << "[CUDA FATAL] Single short-progression job exceeded MAX_HITS ("
                          << hit_count << " > " << MAX_HITS << ")\n";
                std::exit(1);
            }
            size_t half = count / 2;
            run_short_range(jobs_ptr, half, out_sols, primitive_only);
            run_short_range(jobs_ptr + half, count - half, out_sols, primitive_only);
            return;
        }

        uint64_t sub_cands = 0;
        for (size_t i = 0; i < count; ++i) sub_cands += jobs_ptr[i].total_len;
        gpu_cands_sieved += sub_cands;

        if (hit_count > 0) {
            CUDA_CHECK(cudaMemcpy(h_hits.data(), d_hits, hit_count * sizeof(CudaCandidateHit), cudaMemcpyDeviceToHost));
            for (unsigned int i = 0; i < hit_count; ++i) {
                check_single_Z(k, h_hits[i].d, h_hits[i].eps, h_hits[i].Z, cpu_eng.tables, out_sols, nullptr, primitive_only);
            }
        }
    }

    void flush_short_gpu(std::vector<Solution>& out_sols, bool primitive_only) {
        if (h_short_jobs.empty()) return;
        run_short_range(h_short_jobs.data(), h_short_jobs.size(), out_sols, primitive_only);
        h_short_jobs.clear();
    }

    void flush_gpu(std::vector<Solution>& out_sols, bool primitive_only) {
        flush_long_gpu(out_sols, primitive_only);
        flush_short_gpu(out_sols, primitive_only);
    }

    void enqueue_progression(
        uint64_t d, int eps, uint64_t Z0, uint64_t M, uint64_t Z_max,
        std::vector<Solution>& out_sols, bool primitive_only
    ) {
        if (Z0 > Z_max) return;
        unsigned __int128 span = Z_max - Z0;
        uint64_t N = (static_cast<unsigned __int128>(M) > span) ? 1ULL : static_cast<uint64_t>(span / M + 1);

        if (N == 1) {
            check_single_Z(k, d, eps, Z0, cpu_eng.tables, out_sols, nullptr, primitive_only);
            cpu_cands_sieved += 1;
            return;
        }
        if (N <= 64) {
            h_short_jobs.push_back(CudaProgressionJob{d, Z0, M, static_cast<unsigned int>(N), eps});
            if (h_short_jobs.size() >= BATCH_JOBS) flush_short_gpu(out_sols, primitive_only);
            return;
        }

        uint64_t cur_Z0 = Z0;
        uint64_t rem_len = N;
        while (rem_len > 0) {
            uint64_t chunk = std::min<uint64_t>(rem_len, MAX_LEN_PER_JOB);
            if (chunk == 1ULL) {
                check_single_Z(k, d, eps, cur_Z0, cpu_eng.tables, out_sols, nullptr, primitive_only);
                cpu_cands_sieved += 1;
            } else if (chunk <= 64) {
                h_short_jobs.push_back(CudaProgressionJob{d, cur_Z0, M, static_cast<unsigned int>(chunk), eps});
                if (h_short_jobs.size() >= BATCH_JOBS) flush_short_gpu(out_sols, primitive_only);
            } else {
                h_long_jobs.push_back(CudaProgressionJob{d, cur_Z0, M, static_cast<unsigned int>(chunk), eps});
                queued_long_cands += chunk;
                if (h_long_jobs.size() >= BATCH_JOBS || queued_long_cands >= MAX_LONG_CANDS_PER_LAUNCH) {
                    flush_long_gpu(out_sols, primitive_only);
                }
            }
            if (rem_len > chunk) cur_Z0 += chunk * M;
            rem_len -= chunk;
        }
    }

    void submit_divisor(
        uint64_t d, const std::vector<uint64_t>& roots, uint64_t Z_max,
        std::vector<Solution>& sols, bool primitive_only, uint64_t Z_floor = 0
    ) {
        if (roots.empty()) return;
        uint64_t Z_min = (d > 100) ? static_cast<uint64_t>(static_cast<long double>(d) * 3.8473L) : 1ULL;
        if (Z_floor > Z_min) Z_min = Z_floor;
        if (Z_min > Z_max) return;

        if (cpu_eng.mod9_locked) {
            if (d % 3 == 0) return;
            uint64_t d3 = d % 3;
            int eps = (cpu_eng.delta_mod9 == 1) ? ((d3 == 1) ? -1 : +1) : ((d3 == 1) ? +1 : -1);
            int64_t d27 = static_cast<int64_t>(d % 27);
            int64_t num27 = (6 * ((d27 * d27 * d27) % 27) - eps * static_cast<int64_t>(k % 27)) % 27;
            if (num27 < 0) num27 += 27;
            uint64_t z_mod9 = (3 * (static_cast<uint64_t>(num27 / 9) % 3) + (d % 9)) % 9;
            static constexpr uint64_t INV_MOD9[9] = {0, 1, 5, 0, 7, 2, 0, 4, 8};
            uint64_t inv_d9 = INV_MOD9[d % 9];

            unsigned __int128 M128 = static_cast<unsigned __int128>(d) * 9;
            bool odd_d = ((d & 1ULL) != 0);
            if (odd_d) M128 <<= 1;
            uint64_t target_parity = (k + 1ULL) & 1ULL;

            for (uint64_t r : roots) {
                uint64_t rd = (eps > 0) ? ((r == 0) ? 0 : (d - r)) : r;
                uint64_t u = ((z_mod9 + 9 - (rd % 9)) * inv_d9) % 9;
                unsigned __int128 Z_base = static_cast<unsigned __int128>(rd) + static_cast<unsigned __int128>(u) * d;
                if (odd_d && (static_cast<uint64_t>(Z_base & 1ULL) != target_parity)) {
                    Z_base += static_cast<unsigned __int128>(d) * 9;
                }
                if (Z_base < Z_min) {
                    if (M128 > Z_max) continue;
                    unsigned __int128 jmp = (Z_min - Z_base + M128 - 1) / M128;
                    Z_base += jmp * M128;
                }
                if (Z_base > Z_max) continue;
                uint64_t Z0 = static_cast<uint64_t>(Z_base);
                if (M128 > Z_max - Z0) {
                    check_single_Z(k, d, eps, Z0, cpu_eng.tables, sols, nullptr, primitive_only);
                    cpu_cands_sieved += 1;
                } else {
                    enqueue_progression(d, eps, Z0, static_cast<uint64_t>(M128), Z_max, sols, primitive_only);
                }
            }
        } else {
            bool odd_d = ((d & 1ULL) != 0);
            unsigned __int128 M128 = odd_d ? (static_cast<unsigned __int128>(d) << 1) : static_cast<unsigned __int128>(d);
            uint64_t target_parity = (k + 1ULL) & 1ULL;
            for (int eps : {-1, +1}) {
                for (uint64_t r : roots) {
                    uint64_t rd = (eps > 0) ? ((r == 0) ? 0 : (d - r)) : r;
                    unsigned __int128 Z_base = rd;
                    if (odd_d && (static_cast<uint64_t>(Z_base & 1ULL) != target_parity)) Z_base += d;
                    if (Z_base < Z_min) {
                        if (M128 > Z_max) continue;
                        unsigned __int128 jmp = (Z_min - Z_base + M128 - 1) / M128;
                        Z_base += jmp * M128;
                    }
                    if (Z_base > Z_max) continue;
                    uint64_t Z0 = static_cast<uint64_t>(Z_base);
                    if (M128 > Z_max - Z0) {
                        check_single_Z(k, d, eps, Z0, cpu_eng.tables, sols, nullptr, primitive_only);
                        cpu_cands_sieved += 1;
                    } else {
                        enqueue_progression(d, eps, Z0, static_cast<uint64_t>(M128), Z_max, sols, primitive_only);
                    }
                }
            }
        }
    }

    void run_tree(
        uint64_t D_max, uint64_t Z_max, std::vector<Solution>& sols,
        bool primitive_only, bool split_only, uint64_t P_bound = 0, uint64_t Z_floor = 0
    ) {
        uint64_t P_max = (P_bound > 0) ? P_bound : D_max;
        auto primes = cpu_eng.build_admissible_primes(P_max, split_only);
        if (!split_only && D_max >= 1) {
            submit_divisor(1, {0}, Z_max, sols, primitive_only, Z_floor);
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
                    submit_divisor(d_next, combined, Z_max, sols, primitive_only, Z_floor);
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
        dfs(dfs, 0, 1, {0});
        flush_gpu(sols, primitive_only);
    }

    void run_window(
        uint64_t D_lo, uint64_t D_hi, uint64_t Z_max,
        std::vector<Solution>& sols, bool primitive_only, uint64_t Z_floor = 0
    ) {
        if (D_lo > D_hi || D_hi == 0) return;
        if (D_lo == 0) D_lo = 1;
        uint64_t sq = static_cast<uint64_t>(std::sqrt(static_cast<long double>(D_hi))) + 2;
        std::vector<bool> is_comp(sq + 1, false);
        std::vector<uint64_t> small_primes;
        for (uint64_t i = 2; i <= sq; ++i) {
            if (!is_comp[i]) {
                small_primes.push_back(i);
                if (i * i <= sq) for (uint64_t j = i * i; j <= sq; j += i) is_comp[j] = true;
            }
        }
        uint64_t len = D_hi - D_lo + 1;
        std::vector<uint64_t> rem(len);
        std::vector<std::vector<std::pair<uint64_t, int>>> factors(len);
        std::vector<uint8_t> dead(len, 0);
        for (uint64_t i = 0; i < len; ++i) {
            uint64_t d = D_lo + i;
            rem[i] = d;
            if (cpu_eng.mod9_locked && (d % 3 == 0)) dead[i] = 1;
        }
        for (uint64_t p : small_primes) {
            uint64_t first = ((D_lo + p - 1) / p) * p;
            if (cpu_eng.mod9_locked && p == 3) {
                for (uint64_t x = first; x <= D_hi; x += p) dead[x - D_lo] = 1;
                continue;
            }
            if (k % p != 0 && cubic::cbrt_mod_prime(k, p).empty()) {
                for (uint64_t x = first; x <= D_hi; x += p) dead[x - D_lo] = 1;
                continue;
            }
            for (uint64_t x = first; x <= D_hi; x += p) {
                uint64_t idx = x - D_lo;
                if (dead[idx]) continue;
                int e = 0;
                while (rem[idx] % p == 0) { rem[idx] /= p; ++e; }
                factors[idx].push_back({p, e});
            }
        }

        unsigned n_threads = std::max(1u, std::thread::hardware_concurrency());
        std::atomic<uint64_t> next_idx{0};
        std::vector<std::vector<std::pair<uint64_t, std::vector<uint64_t>>>> thread_out(n_threads);
        std::vector<std::thread> workers;

        for (unsigned tid = 0; tid < n_threads; ++tid) {
            workers.emplace_back([&, tid]() {
                auto& local = thread_out[tid];
                while (true) {
                    uint64_t base = next_idx.fetch_add(4096, std::memory_order_relaxed);
                    if (base >= len) break;
                    uint64_t end = std::min<uint64_t>(len, base + 4096);
                    for (uint64_t idx = base; idx < end; ++idx) {
                        if (dead[idx]) continue;
                        uint64_t d = D_lo + idx;
                        uint64_t q = rem[idx];
                        if (q > 1) {
                            if (k % q != 0 && cubic::cbrt_mod_prime(k, q).empty()) continue;
                            factors[idx].push_back({q, 1});
                        }
                        uint64_t cur_mod = 1;
                        std::vector<uint64_t> cur_roots = {0};
                        bool ok = true;
                        for (auto [p, e] : factors[idx]) {
                            auto rts = cubic::cbrt_mod_prime(k, p);
                            if (rts.empty()) { ok = false; break; }
                            uint64_t pe = p;
                            for (int s = 2; s <= e; ++s) {
                                rts = cubic::lift_cbrt_prime_power(k, p, pe, pe * p, rts);
                                if (rts.empty()) { ok = false; break; }
                                pe *= p;
                            }
                            if (!ok) break;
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
                                        nxt.push_back(ra + cubic::mul_mod(diff, inv_m, pe) * cur_mod);
                                    }
                                }
                                cur_mod *= pe;
                                cur_roots = std::move(nxt);
                            }
                        }
                        if (ok && !cur_roots.empty()) {
                            local.push_back({d, std::move(cur_roots)});
                        }
                    }
                }
            });
        }
        for (auto& th : workers) th.join();
        for (unsigned tid = 0; tid < n_threads; ++tid) {
            for (const auto& [d, rts] : thread_out[tid]) {
                submit_divisor(d, rts, Z_max, sols, primitive_only, Z_floor);
            }
        }
        flush_gpu(sols, primitive_only);
    }

    // Full-GPU Turbo Golden-Sweep:
    //   - Macro-tiled L2 small-prime sieve on multi-core CPU
    //   - GPU batch Montgomery modular cube-root offload for all large prime cofactors q > sqrt(D_end)
    //   - 100% GPU progression offload (both short 2..64 and long >64 with exact tail mask!)
    void run_golden_sweep(
        uint64_t D_start, uint64_t D_end, uint64_t X_lo, uint64_t X_hi,
        std::vector<Solution>& sols, bool primitive_only
    ) {
        if (D_start > D_end || D_end == 0) return;
        if (D_start == 0) D_start = 1;

        uint64_t sq = static_cast<uint64_t>(std::sqrt(static_cast<long double>(D_end))) + 2;
        std::vector<uint8_t> is_comp(sq + 1, 0);
        struct PrePrime {
            uint32_t p;
            uint8_t  n_roots;
            bool     div_k;
            uint64_t roots[3];
        };
        std::vector<PrePrime> s_primes;
        s_primes.reserve(static_cast<size_t>(sq / std::max(1.0, std::log(static_cast<double>(sq))) * 1.15));

        for (uint64_t i = 2; i <= sq; ++i) {
            if (!is_comp[i]) {
                PrePrime pp{};
                pp.p = static_cast<uint32_t>(i);
                pp.div_k = (k % i == 0);
                uint64_t rbuf[3];
                pp.n_roots = static_cast<uint8_t>(cubic::cbrt_mod_prime_arr(k, i, rbuf));
                for (uint8_t j = 0; j < pp.n_roots; ++j) pp.roots[j] = rbuf[j];
                s_primes.push_back(pp);
                if (i * i <= sq) {
                    for (uint64_t j = i * i; j <= sq; j += i) is_comp[j] = 1;
                }
            }
        }

        constexpr uint64_t MACRO_LEN = 4194304; // 4M divisors per GPU-pipelined macro-batch
        constexpr uint64_t SUB_TILE  = 65536;   // L2-resident 64K cache tile per CPU thread
        constexpr int MAX_FAC = 16;

        std::vector<uint64_t> m_rem(MACRO_LEN);
        std::vector<uint8_t>  m_dead(MACRO_LEN);
        std::vector<uint8_t>  m_fcnt(MACRO_LEN);
        std::vector<uint32_t> m_pidx(MACRO_LEN * MAX_FAC);
        std::vector<uint8_t>  m_fe(MACRO_LEN * MAX_FAC);
        std::vector<uint32_t> m_qslot(MACRO_LEN);

        unsigned n_threads = std::max(1u, std::thread::hardware_concurrency());
        std::mutex sol_mtx;

        struct ThreadOut {
            uint64_t cands1 = 0;
            std::vector<uint32_t> q_indices;
            std::vector<CudaProgressionJob> long_jobs;
            std::vector<CudaProgressionJob> short_jobs;
        };
        std::vector<ThreadOut> tout(n_threads);
        for (unsigned t = 0; t < n_threads; ++t) {
            tout[t].q_indices.reserve(MACRO_LEN / n_threads);
            tout[t].long_jobs.reserve(131072);
            tout[t].short_jobs.reserve(131072);
        }

        const long double X_lo_ld = static_cast<long double>(X_lo);
        const long double X_hi_ld = static_cast<long double>(X_hi);

        for (uint64_t m_lo = D_start; m_lo <= D_end; m_lo += MACRO_LEN) {
            uint64_t m_hi = std::min<uint64_t>(D_end, m_lo + MACRO_LEN - 1);
            uint64_t m_len = m_hi - m_lo + 1;

            // Phase 1: Parallel L2-tiled small-prime sieve across 8 CPU cores
            std::atomic<uint64_t> next_sub{0};
            std::vector<std::thread> workers;
            for (unsigned tid = 0; tid < n_threads; ++tid) {
                tout[tid].q_indices.clear();
                tout[tid].long_jobs.clear();
                tout[tid].short_jobs.clear();
                tout[tid].cands1 = 0;
                workers.emplace_back([&, tid]() {
                    auto& q_idx_vec = tout[tid].q_indices;
                    while (true) {
                        uint64_t off = next_sub.fetch_add(SUB_TILE, std::memory_order_relaxed);
                        if (off >= m_len) break;
                        uint64_t s_len = std::min<uint64_t>(SUB_TILE, m_len - off);
                        uint64_t t_lo = m_lo + off;
                        uint64_t t_hi = t_lo + s_len - 1;

                        for (uint64_t i = 0; i < s_len; ++i) {
                            uint64_t d = t_lo + i;
                            m_rem[off + i]  = d;
                            m_fcnt[off + i] = 0;
                            m_dead[off + i] = (cpu_eng.mod9_locked && (d % 3ULL == 0ULL)) ? 1 : 0;
                        }

                        for (uint32_t pi = 0; pi < s_primes.size(); ++pi) {
                            const auto& pp = s_primes[pi];
                            uint64_t p = pp.p;
                            if (p * p > t_hi) break;
                            uint64_t first = ((t_lo + p - 1ULL) / p) * p;
                            if ((cpu_eng.mod9_locked && p == 3ULL) || (!pp.div_k && pp.n_roots == 0)) {
                                for (uint64_t x = first; x <= t_hi; x += p) m_dead[off + (x - t_lo)] = 1;
                                continue;
                            }
                            for (uint64_t x = first; x <= t_hi; x += p) {
                                uint64_t pos = off + (x - t_lo);
                                if (m_dead[pos]) continue;
                                uint8_t e = 0;
                                while (m_rem[pos] % p == 0ULL) { m_rem[pos] /= p; ++e; }
                                uint8_t c = m_fcnt[pos];
                                if (c < MAX_FAC) {
                                    m_pidx[pos * MAX_FAC + c] = pi;
                                    m_fe[pos * MAX_FAC + c]   = e;
                                    m_fcnt[pos] = c + 1;
                                }
                            }
                        }

                        for (uint64_t i = 0; i < s_len; ++i) {
                            uint32_t pos = static_cast<uint32_t>(off + i);
                            if (!m_dead[pos] && m_rem[pos] > 1ULL) {
                                q_idx_vec.push_back(pos);
                            }
                        }
                    }
                });
            }
            for (auto& th : workers) th.join();

            // Phase 2: Offload ALL large-prime cofactor cube roots to A10 GPU!
            h_cbrt_in.clear();
            for (unsigned tid = 0; tid < n_threads; ++tid) {
                for (uint32_t pos : tout[tid].q_indices) {
                    m_qslot[pos] = static_cast<uint32_t>(h_cbrt_in.size());
                    h_cbrt_in.push_back(m_rem[pos]);
                }
            }
            size_t total_q = h_cbrt_in.size();
            size_t q_offset = 0;
            while (q_offset < total_q) {
                unsigned int batch_q = static_cast<unsigned int>(std::min<size_t>(MAX_CBRT_BATCH, total_q - q_offset));
                CUDA_CHECK(cudaMemcpy(d_cbrt_in, h_cbrt_in.data() + q_offset, batch_q * sizeof(unsigned long long), cudaMemcpyHostToDevice));
                unsigned int grid_q = (batch_q + 255u) / 256u;
                cuda_batch_cbrt_kernel<<<grid_q, 256>>>(d_cbrt_in, batch_q, k, d_cbrt_out);
                CUDA_CHECK(cudaGetLastError());
                if (h_cbrt_out.size() < total_q) h_cbrt_out.resize(total_q);
                CUDA_CHECK(cudaMemcpy(h_cbrt_out.data() + q_offset, d_cbrt_out, batch_q * sizeof(GpuPrimeRoots), cudaMemcpyDeviceToHost));
                q_offset += batch_q;
            }

            // Phase 3: Parallel CRT root assembly + progression emission across 8 CPU cores
            std::atomic<uint64_t> next_crt{0};
            workers.clear();
            for (unsigned tid = 0; tid < n_threads; ++tid) {
                workers.emplace_back([&, tid]() {
                    uint64_t cur_roots_buf[6561];
                    uint64_t nxt_roots_buf[6561];
                    std::vector<uint64_t> cur_overflow;
                    std::vector<uint64_t> nxt_overflow;
                    auto& l_jobs = tout[tid].long_jobs;
                    auto& s_jobs = tout[tid].short_jobs;
                    uint64_t local_c1 = 0;

                    while (true) {
                        uint64_t base = next_crt.fetch_add(16384, std::memory_order_relaxed);
                        if (base >= m_len) break;
                        uint64_t end = std::min<uint64_t>(m_len, base + 16384);

                        for (uint64_t pos = base; pos < end; ++pos) {
                            if (m_dead[pos]) continue;
                            uint64_t q_large = m_rem[pos];
                            const GpuPrimeRoots* qr_ptr = nullptr;
                            if (q_large > 1ULL) {
                                qr_ptr = &h_cbrt_out[m_qslot[pos]];
                                if (qr_ptr->n_roots == 0u) continue;
                            }

                            uint64_t d = m_lo + pos;
                            long double d_ld = static_cast<long double>(d);
                            if (d_ld >= X_hi_ld) continue;

                            long double z_hi_3 = d_ld * (3.0L * X_hi_ld * X_hi_ld - 3.0L * d_ld * X_hi_ld + d_ld * d_ld) + k;
                            uint64_t Z_hi_d = static_cast<uint64_t>(std::cbrtl(z_hi_3)) + 4ULL;
                            uint64_t Z_canon_min = (d > 100ULL) ? static_cast<uint64_t>(d_ld * 3.8473L) : 1ULL;
                            if (Z_canon_min > Z_hi_d) continue;

                            uint64_t Z_lo_d = Z_canon_min;
                            if (X_lo_ld > d_ld) {
                                long double z_lo_3 = d_ld * (3.0L * X_lo_ld * X_lo_ld - 3.0L * d_ld * X_lo_ld + d_ld * d_ld) - k;
                                if (z_lo_3 > 8.0L) {
                                    uint64_t z_lo_est = static_cast<uint64_t>(std::cbrtl(z_lo_3));
                                    if (z_lo_est > 4ULL && z_lo_est - 4ULL > Z_lo_d) Z_lo_d = z_lo_est - 4ULL;
                                }
                            }
                            if (Z_lo_d > Z_hi_d) continue;

                            uint64_t cur_mod = 1ULL;
                            size_t cur_n = 1;
                            cur_roots_buf[0] = 0ULL;
                            bool using_heap = false;
                            bool ok = true;

                            auto merge_array = [&](uint64_t pe, const uint64_t* rts, size_t rn) {
                                if (rn == 0) { ok = false; return; }
                                const size_t new_n = cur_n * rn;
                                if (!using_heap && new_n > 6561) {
                                    cur_overflow.assign(cur_roots_buf, cur_roots_buf + cur_n);
                                    using_heap = true;
                                }
                                if (cur_mod == 1ULL) {
                                    cur_mod = pe;
                                    cur_n = rn;
                                    if (using_heap) {
                                        cur_overflow.assign(rts, rts + rn);
                                    } else {
                                        for (size_t j = 0; j < rn; ++j) cur_roots_buf[j] = rts[j];
                                    }
                                } else {
                                    uint64_t inv_m = cubic::inv_mod(cur_mod % pe, pe);
                                    if (using_heap) {
                                        nxt_overflow.resize(new_n);
                                        size_t out_k = 0;
                                        for (size_t a = 0; a < cur_n; ++a) {
                                            uint64_t ra = cur_overflow[a];
                                            uint64_t ra_m = ra % pe;
                                            for (size_t b = 0; b < rn; ++b) {
                                                uint64_t rb = rts[b];
                                                uint64_t diff = (rb >= ra_m) ? (rb - ra_m) : (pe - (ra_m - rb));
                                                nxt_overflow[out_k++] = ra + cubic::mul_mod(diff, inv_m, pe) * cur_mod;
                                            }
                                        }
                                        cur_overflow.swap(nxt_overflow);
                                        cur_mod *= pe;
                                        cur_n = out_k;
                                    } else {
                                        size_t out_k = 0;
                                        for (size_t a = 0; a < cur_n; ++a) {
                                            uint64_t ra = cur_roots_buf[a];
                                            uint64_t ra_m = ra % pe;
                                            for (size_t b = 0; b < rn; ++b) {
                                                uint64_t rb = rts[b];
                                                uint64_t diff = (rb >= ra_m) ? (rb - ra_m) : (pe - (ra_m - rb));
                                                nxt_roots_buf[out_k++] = ra + cubic::mul_mod(diff, inv_m, pe) * cur_mod;
                                            }
                                        }
                                        cur_mod *= pe;
                                        cur_n = out_k;
                                        for (size_t j = 0; j < cur_n; ++j) cur_roots_buf[j] = nxt_roots_buf[j];
                                    }
                                }
                            };

                            uint8_t nf = m_fcnt[pos];
                            for (uint8_t fi = 0; fi < nf; ++fi) {
                                const auto& pp = s_primes[m_pidx[pos * MAX_FAC + fi]];
                                uint8_t e = m_fe[pos * MAX_FAC + fi];
                                if (e == 1) {
                                    if (pp.n_roots == 0) { ok = false; break; }
                                    merge_array(pp.p, pp.roots, pp.n_roots);
                                } else {
                                    std::vector<uint64_t> rts(pp.roots, pp.roots + pp.n_roots);
                                    if (rts.empty()) { ok = false; break; }
                                    uint64_t pe = pp.p;
                                    for (uint8_t s = 2; s <= e; ++s) {
                                        rts = cubic::lift_cbrt_prime_power(k, pp.p, pe, pe * pp.p, rts);
                                        if (rts.empty()) { ok = false; break; }
                                        pe *= pp.p;
                                    }
                                    if (!ok) break;
                                    merge_array(pe, rts.data(), rts.size());
                                }
                                if (!ok) break;
                            }
                            if (ok && q_large > 1ULL) {
                                uint64_t qr_u64[3] = {qr_ptr->r[0], qr_ptr->r[1], qr_ptr->r[2]};
                                merge_array(q_large, qr_u64, qr_ptr->n_roots);
                            }
                            if (!ok || cur_n == 0) continue;
                            const uint64_t* active_roots = using_heap ? cur_overflow.data() : cur_roots_buf;

                            if (cpu_eng.mod9_locked) {
                                uint64_t d3 = d % 3ULL;
                                int eps = (cpu_eng.delta_mod9 == 1) ? ((d3 == 1ULL) ? -1 : +1) : ((d3 == 1ULL) ? +1 : -1);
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

                                for (size_t ri = 0; ri < cur_n; ++ri) {
                                    uint64_t r = active_roots[ri];
                                    uint64_t rd = (eps > 0) ? ((r == 0ULL) ? 0ULL : (d - r)) : r;
                                    uint64_t u = ((z_mod9 + 9ULL - (rd % 9ULL)) * inv_d9) % 9ULL;
                                    unsigned __int128 Z_base = static_cast<unsigned __int128>(rd) + static_cast<unsigned __int128>(u) * d;
                                    if (odd_d && (static_cast<uint64_t>(Z_base & 1ULL) != target_parity)) {
                                        Z_base += static_cast<unsigned __int128>(d) * 9ULL;
                                    }
                                    if (Z_base < Z_lo_d) {
                                        if (M128 > Z_hi_d) continue;
                                        unsigned __int128 jmp = (Z_lo_d - Z_base + M128 - 1ULL) / M128;
                                        Z_base += jmp * M128;
                                    }
                                    if (Z_base > Z_hi_d) continue;
                                    uint64_t Z0 = static_cast<uint64_t>(Z_base);
                                    if (M128 > Z_hi_d - Z0) {
                                        check_single_Z(k, d, eps, Z0, cpu_eng.tables, sols, &sol_mtx, primitive_only);
                                        local_c1 += 1ULL;
                                    } else {
                                        uint64_t M = static_cast<uint64_t>(M128);
                                        uint64_t N = (Z_hi_d - Z0) / M + 1ULL;
                                        if (N <= 64ULL) {
                                            s_jobs.push_back(CudaProgressionJob{d, Z0, M, static_cast<unsigned int>(N), eps});
                                        } else if (N <= MAX_LEN_PER_JOB) {
                                            l_jobs.push_back(CudaProgressionJob{d, Z0, M, static_cast<unsigned int>(N), eps});
                                        } else {
                                            uint64_t cz = Z0, rem_n = N;
                                            while (rem_n > 0ULL) {
                                                uint64_t ch = std::min<uint64_t>(rem_n, MAX_LEN_PER_JOB);
                                                if (ch == 1ULL) {
                                                    check_single_Z(k, d, eps, cz, cpu_eng.tables, sols, &sol_mtx, primitive_only);
                                                    local_c1 += 1ULL;
                                                } else if (ch <= 64ULL) {
                                                    s_jobs.push_back(CudaProgressionJob{d, cz, M, static_cast<unsigned int>(ch), eps});
                                                } else {
                                                    l_jobs.push_back(CudaProgressionJob{d, cz, M, static_cast<unsigned int>(ch), eps});
                                                }
                                                if (rem_n > ch) cz += ch * M;
                                                rem_n -= ch;
                                            }
                                        }
                                    }
                                }
                            } else {
                                bool odd_d = ((d & 1ULL) != 0ULL);
                                unsigned __int128 M128 = odd_d ? (static_cast<unsigned __int128>(d) << 1) : static_cast<unsigned __int128>(d);
                                uint64_t target_parity = (k + 1ULL) & 1ULL;
                                for (int eps : {-1, +1}) {
                                    for (size_t ri = 0; ri < cur_n; ++ri) {
                                        uint64_t r = active_roots[ri];
                                        uint64_t rd = (eps > 0) ? ((r == 0ULL) ? 0ULL : (d - r)) : r;
                                        unsigned __int128 Z_base = rd;
                                        if (odd_d && (static_cast<uint64_t>(Z_base & 1ULL) != target_parity)) Z_base += d;
                                        if (Z_base < Z_lo_d) {
                                            if (M128 > Z_hi_d) continue;
                                            unsigned __int128 jmp = (Z_lo_d - Z_base + M128 - 1ULL) / M128;
                                            Z_base += jmp * M128;
                                        }
                                        if (Z_base > Z_hi_d) continue;
                                        uint64_t Z0 = static_cast<uint64_t>(Z_base);
                                        if (M128 > Z_hi_d - Z0) {
                                            check_single_Z(k, d, eps, Z0, cpu_eng.tables, sols, &sol_mtx, primitive_only);
                                            local_c1 += 1ULL;
                                        } else {
                                            uint64_t M = static_cast<uint64_t>(M128);
                                            uint64_t N = (Z_hi_d - Z0) / M + 1ULL;
                                            if (N <= 64ULL) {
                                                s_jobs.push_back(CudaProgressionJob{d, Z0, M, static_cast<unsigned int>(N), eps});
                                            } else if (N <= MAX_LEN_PER_JOB) {
                                                l_jobs.push_back(CudaProgressionJob{d, Z0, M, static_cast<unsigned int>(N), eps});
                                            } else {
                                                uint64_t cz = Z0, rem_n = N;
                                                while (rem_n > 0ULL) {
                                                    uint64_t ch = std::min<uint64_t>(rem_n, MAX_LEN_PER_JOB);
                                                    if (ch == 1ULL) {
                                                        check_single_Z(k, d, eps, cz, cpu_eng.tables, sols, &sol_mtx, primitive_only);
                                                        local_c1 += 1ULL;
                                                    } else if (ch <= 64ULL) {
                                                        s_jobs.push_back(CudaProgressionJob{d, cz, M, static_cast<unsigned int>(ch), eps});
                                                    } else {
                                                        l_jobs.push_back(CudaProgressionJob{d, cz, M, static_cast<unsigned int>(ch), eps});
                                                    }
                                                    if (rem_n > ch) cz += ch * M;
                                                    rem_n -= ch;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    tout[tid].cands1 = local_c1;
                });
            }
            for (auto& th : workers) th.join();

            // Phase 4: Flush both long & short GPU progression queues
            for (unsigned tid = 0; tid < n_threads; ++tid) {
                cpu_cands_sieved += tout[tid].cands1;
                for (const auto& jb : tout[tid].long_jobs) {
                    h_long_jobs.push_back(jb);
                    queued_long_cands += jb.total_len;
                    if (h_long_jobs.size() >= BATCH_JOBS || queued_long_cands >= MAX_LONG_CANDS_PER_LAUNCH) {
                        flush_long_gpu(sols, primitive_only);
                    }
                }
                for (const auto& jb : tout[tid].short_jobs) {
                    h_short_jobs.push_back(jb);
                    if (h_short_jobs.size() >= BATCH_JOBS) flush_short_gpu(sols, primitive_only);
                }
            }
            flush_gpu(sols, primitive_only);
        }
    }

    // Booker-Sutherland Fan Blindspot 3^w Sniper: searches d in [D_min, D_max] up to Z_max = 1.8e19!
    ThreeCubesEngine::SearchStats run_blindspot_sniper(
        uint64_t D_min, uint64_t D_max, uint64_t Z_max, uint64_t P_bound,
        std::vector<Solution>& sols
    ) {
        auto primes = cpu_eng.build_admissible_primes(P_bound, true);
        unsigned n_threads = std::max(1u, std::thread::hardware_concurrency());
        std::atomic<size_t> next_i{0};
        std::mutex sol_mtx;
        std::vector<ThreeCubesEngine::SearchStats> tstats(n_threads);
        std::vector<std::thread> workers;

        for (unsigned tid = 0; tid < n_threads; ++tid) {
            workers.emplace_back([&, tid]() {
                ThreeCubesEngine::SearchStats local{};
                auto dfs = [&](auto& self, size_t start_idx, uint64_t d_cur, const std::vector<uint64_t>& r_cur) -> void {
                    for (size_t idx = start_idx; idx < primes.size(); ++idx) {
                        uint64_t p = primes[idx].p;
                        if (d_cur > D_max / p) break;
                        uint64_t d_next = d_cur * p;
                        uint64_t inv_d = cubic::inv_mod(d_cur % p, p);
                        std::vector<uint64_t> combined;
                        combined.reserve(r_cur.size() * 3);
                        for (uint64_t ra : r_cur) {
                            uint64_t ra_m = ra % p;
                            for (uint8_t j = 0; j < primes[idx].num_roots; ++j) {
                                uint64_t rb = primes[idx].roots[j];
                                uint64_t diff = (rb >= ra_m) ? (rb - ra_m) : (p - (ra_m - rb));
                                combined.push_back(ra + cubic::mul_mod(diff, inv_d, p) * d_cur);
                            }
                        }
                        if (d_next >= D_min) {
                            local.divisors_visited += 1;
                            local.progressions_tested += combined.size();
                            local.z_candidates_sieved += cpu_eng.process_divisor(
                                d_next, combined.data(), combined.size(), Z_max, sols, &sol_mtx, true
                            );
                        }
                        if (idx + 1 < primes.size() && d_next <= D_max / primes[idx + 1].p) {
                            self(self, idx + 1, d_next, combined);
                        }
                    }
                };
                while (true) {
                    size_t top_i = next_i.fetch_add(1, std::memory_order_relaxed);
                    if (top_i >= primes.size()) break;
                    uint64_t p = primes[top_i].p;
                    if (p > D_max) break;
                    std::vector<uint64_t> r0(primes[top_i].roots, primes[top_i].roots + primes[top_i].num_roots);
                    if (p >= D_min) {
                        local.divisors_visited += 1;
                        local.progressions_tested += r0.size();
                        local.z_candidates_sieved += cpu_eng.process_divisor(p, r0.data(), r0.size(), Z_max, sols, &sol_mtx, true);
                    }
                    if (top_i + 1 < primes.size() && p <= D_max / primes[top_i + 1].p) {
                        dfs(dfs, top_i + 1, p, r0);
                    }
                }
                tstats[tid] = local;
            });
        }
        for (auto& th : workers) th.join();
        ThreeCubesEngine::SearchStats tot{};
        for (const auto& s : tstats) {
            tot.divisors_visited += s.divisors_visited;
            tot.progressions_tested += s.progressions_tested;
            tot.z_candidates_sieved += s.z_candidates_sieved;
        }
        return tot;
    }
};

int main(int argc, char** argv) {
    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (dev_count == 0) return 1;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    if (argc == 1 || std::strcmp(argv[1], "--bench") == 0) {
        std::cout << "=== Full-GPU Turbo Engine v3 (Mont64 + GPU Batch-Cbrt + Zero-Tail Sieve) ===\n"
                  << "  GPU 0: " << prop.name << " (SM " << prop.major << "." << prop.minor << ")\n";
        // Test 1: Short-progression GPU kernel (N <= 64) + GPU Batch-Cbrt on k=192 @ d~3.01e11, X in [1e15, 3e15]
        {
            CudaBatchSieve gs(192, 0);
            std::vector<Solution> sols;
            auto t0 = std::chrono::high_resolution_clock::now();
            gs.run_golden_sweep(301030000000ULL, 301040000000ULL, 1000000000000000ULL, 3000000000000000ULL, sols, true);
            auto t1 = std::chrono::high_resolution_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            if (sols.empty()) {
                std::cerr << "[FAIL] Short-Sieve + Batch-Cbrt missed k=192!\n";
                return 1;
            }
            std::cout << "  [PASS Short-Kernel + GPU-Cbrt k=192 (10M divs)] " << std::fixed << std::setprecision(2)
                      << sec << "s (" << (10.0 / sec) << " Mdiv/s) | gpu_cands=" << gs.gpu_cands_sieved
                      << " cpu_cands=" << gs.cpu_cands_sieved << "\n";
        }
        // Test 2: Warp-progression GPU kernel (N > 64) + tail mask on k=192 @ d~3.01e11, X in [1e15, 2e16]
        {
            CudaBatchSieve gs(192, 0);
            std::vector<Solution> sols;
            auto t0 = std::chrono::high_resolution_clock::now();
            gs.run_golden_sweep(301030000000ULL, 301040000000ULL, 1000000000000000ULL, 20000000000000000ULL, sols, true);
            auto t1 = std::chrono::high_resolution_clock::now();
            double sec = std::chrono::duration<double>(t1 - t0).count();
            if (sols.empty()) {
                std::cerr << "[FAIL] Warp-Sieve + Tail-Mask missed k=192!\n";
                return 1;
            }
            std::cout << "  [PASS Warp-Kernel  + GPU-Cbrt k=192 (10M divs)] " << std::fixed << std::setprecision(2)
                      << sec << "s (" << (10.0 / sec) << " Mdiv/s) | gpu_cands=" << gs.gpu_cands_sieved
                      << " cpu_cands=" << gs.cpu_cands_sieved << "\n";
        }
        return 0;
    }

    if (std::strcmp(argv[1], "--search-tree") == 0 && argc >= 5) {
        uint64_t k = std::stoull(argv[2]);
        uint64_t D_max = std::stoull(argv[3]);
        uint64_t Z_max = std::stoull(argv[4]);
        bool sniper = (argc >= 6 && std::strcmp(argv[5], "--sniper") == 0);
        uint64_t P_bound = (sniper && argc >= 7) ? std::stoull(argv[6]) : 0ULL;
        int gpu_id = (sniper && argc >= 8) ? std::stoi(argv[7]) : ((!sniper && argc >= 6) ? std::stoi(argv[5]) : 0);
        uint64_t Z_floor = (sniper && argc >= 9) ? std::stoull(argv[8]) : ((!sniper && argc >= 7) ? std::stoull(argv[6]) : 0ULL);

        CudaBatchSieve gs(k, gpu_id);
        std::vector<Solution> sols;
        auto t0 = std::chrono::high_resolution_clock::now();
        gs.run_tree(D_max, Z_max, sols, true, sniper, P_bound, Z_floor);
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();

        std::cout << "[CUDA-TREE k=" << k << (sniper ? " SNIPER" : "") << "] D_max=" << D_max
                  << " Z=[" << Z_floor << "," << Z_max << "]"
                  << " | gpu_cands=" << gs.gpu_cands_sieved << " cpu_cands=" << gs.cpu_cands_sieved
                  << " | time=" << std::fixed << std::setprecision(2) << sec << "s ("
                  << ((gs.gpu_cands_sieved + gs.cpu_cands_sieved) / sec / 1e9) << " Gcand/s)\n";
        for (const auto& s : sols) {
            std::cout << "FOUND_SOLUTION k=" << s.k << " x=" << to_string_i128(s.x)
                      << " y=" << to_string_i128(s.y) << " z=" << to_string_i128(s.z)
                      << " d=" << s.d << " prim=" << s.primitive << "\n";
        }
        return 0;
    }

    if (std::strcmp(argv[1], "--search-window") == 0 && argc >= 6) {
        uint64_t k = std::stoull(argv[2]);
        uint64_t D_lo = std::stoull(argv[3]);
        uint64_t D_hi = std::stoull(argv[4]);
        uint64_t Z_max = std::stoull(argv[5]);
        int gpu_id = (argc >= 7) ? std::stoi(argv[6]) : 0;
        uint64_t Z_floor = (argc >= 8) ? std::stoull(argv[7]) : 0ULL;

        CudaBatchSieve gs(k, gpu_id);
        std::vector<Solution> sols;
        auto t0 = std::chrono::high_resolution_clock::now();
        gs.run_window(D_lo, D_hi, Z_max, sols, true, Z_floor);
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();

        std::cout << "[CUDA-WIN k=" << k << "] D=[" << D_lo << "," << D_hi
                  << "] Z=[" << Z_floor << "," << Z_max << "]"
                  << " | gpu_cands=" << gs.gpu_cands_sieved << " cpu_cands=" << gs.cpu_cands_sieved
                  << " | time=" << std::fixed << std::setprecision(2) << sec << "s\n";
        for (const auto& s : sols) {
            std::cout << "FOUND_SOLUTION k=" << s.k << " x=" << to_string_i128(s.x)
                      << " y=" << to_string_i128(s.y) << " z=" << to_string_i128(s.z)
                      << " d=" << s.d << " prim=" << s.primitive << "\n";
        }
        return 0;
    }

    if (std::strcmp(argv[1], "--golden-sweep") == 0 && argc >= 7) {
        uint64_t k = std::stoull(argv[2]);
        uint64_t D_lo = std::stoull(argv[3]);
        uint64_t D_hi = std::stoull(argv[4]);
        uint64_t X_lo = std::stoull(argv[5]);
        uint64_t X_hi = std::stoull(argv[6]);
        int gpu_id = (argc >= 8) ? std::stoi(argv[7]) : 0;

        CudaBatchSieve gs(k, gpu_id);
        std::vector<Solution> sols;
        auto t0 = std::chrono::high_resolution_clock::now();
        gs.run_golden_sweep(D_lo, D_hi, X_lo, X_hi, sols, true);
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();

        std::cout << "[GOLDEN-SWEEP k=" << k << "] D=[" << D_lo << "," << D_hi
                  << "] X=[" << X_lo << "," << X_hi << "]"
                  << " | gpu_cands=" << gs.gpu_cands_sieved << " cpu_cands=" << gs.cpu_cands_sieved
                  << " | time=" << std::fixed << std::setprecision(2) << sec << "s ("
                  << ((D_hi - D_lo + 1) / sec / 1e6) << " Mdiv/s)\n";
        for (const auto& s : sols) {
            std::cout << "FOUND_SOLUTION k=" << s.k << " x=" << to_string_i128(s.x)
                      << " y=" << to_string_i128(s.y) << " z=" << to_string_i128(s.z)
                      << " d=" << s.d << " prim=" << s.primitive << "\n";
        }
        return 0;
    }

    if (std::strcmp(argv[1], "--blindspot-sniper") == 0 && argc >= 7) {
        uint64_t k = std::stoull(argv[2]);
        uint64_t D_min = std::stoull(argv[3]);
        uint64_t D_max = std::stoull(argv[4]);
        uint64_t Z_max = std::stoull(argv[5]);
        uint64_t P_bound = std::stoull(argv[6]);
        int gpu_id = (argc >= 8) ? std::stoi(argv[7]) : 0;

        CudaBatchSieve gs(k, gpu_id);
        std::vector<Solution> sols;
        auto t0 = std::chrono::high_resolution_clock::now();
        auto st = gs.run_blindspot_sniper(D_min, D_max, Z_max, P_bound, sols);
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();

        std::cout << "[BLINDSPOT-SNIPER k=" << k << "] D=[" << D_min << "," << D_max
                  << "] Z_max=" << Z_max << " P=" << P_bound
                  << " | divs=" << st.divisors_visited << " progs=" << st.progressions_tested
                  << " cpu_cands=" << st.z_candidates_sieved
                  << " | time=" << std::fixed << std::setprecision(2) << sec << "s\n";
        for (const auto& s : sols) {
            std::cout << "FOUND_SOLUTION k=" << s.k << " x=" << to_string_i128(s.x)
                      << " y=" << to_string_i128(s.y) << " z=" << to_string_i128(s.z)
                      << " d=" << s.d << " prim=" << s.primitive << "\n";
        }
        return 0;
    }

    std::cerr << "Usage:\n"
              << "  " << argv[0] << " --bench\n"
              << "  " << argv[0] << " --search-tree <k> <D_max> <Z_max> [--sniper [P_bound] [gpu_id] [Z_floor]]\n"
              << "  " << argv[0] << " --search-window <k> <D_lo> <D_hi> <Z_max> [gpu_id] [Z_floor]\n"
              << "  " << argv[0] << " --golden-sweep <k> <D_lo> <D_hi> <X_lo> <X_hi> [gpu_id]\n"
              << "  " << argv[0] << " --blindspot-sniper <k> <D_min> <D_max> <Z_max> <P_bound> [gpu_id]\n";
    return 1;
}
