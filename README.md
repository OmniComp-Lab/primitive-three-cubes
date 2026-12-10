# primitive-three-cubes

Open-source C++17 / CUDA / ARM64 NEON codebase by G. Cao accompanying the paper **"On Primitive Solutions to `x^3 + y^3 + z^3 = k` for Non-Cube-Free `k`"**.

Unlike existing divisor-sieve packages restricted to cube-free targets, this solver supports **non-cube-free integers `k = k_0 m^3`** (such as `k = 375 = 3 * 5^3` and `k = 600 = 75 * 2^3`), including exact ramified prime-power cube-root lifting (`p^e | d` when `p^3 | k`) and primitive solution filtering (`gcd(x, y, z) = 1`).

## Repository Contents

- `src/singular_series.cpp` — Artin `L(1, \rho_{K/Q})` accelerated Heath-Brown singular series evaluator (via functional-equation Mellin series + Cornacchia `4p = A^2 + 27B^2`), reproducing all 14 benchmark entries of Booker & Sutherland (*PNAS* 2021, Table 1) to 6 decimal places (`0.000000` max discrepancy) and computing exact primitive/total densities for non-cube-free `k`.
- `src/u256_math.hpp` — Register-resident 256-bit unsigned integer arithmetic (`Z` up to `1.8e19` / 21-digit `X` with zero heap allocations).
- `src/cubic_modular.hpp` — Host/device 64-bit divisionless Montgomery arithmetic (`Mont64`), forward-only Adleman–Manders–Miller cube-root extraction, and general ramified Hensel prime-power lifting.
- `src/bp_qrs_sieve.hpp` — 64-way scalar and 128-way ARM64 NEON (`uint64x2_t`) bit-parallel quadratic-residue sieve (BP-QRS).
- `src/divisor_tree.hpp` — Prime-factored DFS divisor tree and segmented window solver.
- `src/cuda_sieve.cu` — Full-GPU CUDA divisor-sieve engine (`cuda_batch_cbrt_kernel`, `cuda_short_sieve_kernel`, `cuda_bp_qrs_warp_kernel`; zero register spills under `ptxas -v`).
- `src/metal_sieve.mm` — Optional macOS Apple Silicon Metal + CPU hybrid prototype (`three_cubes_metal`, built automatically by `make all` on `Darwin`).
- `src/main.cpp` — Automated verification suite (testing modular roots/lifts, full 256-bit square verification, and recovering 8 historical solutions up to 21 digits).
- `scripts/heath_brown_density.py` — Standalone Python cross-check of Proposition 2.1, Theorem 2.2, and Artin `L`-function singular-series densities.
- `scripts/run_campaign.py`, `scripts/run_reverse_l20.py` — Checkpointed cluster campaign orchestrators.
- `results/campaign_summary.json` — Telemetry and slice verification summary for the `2.1e7 < d <= 5.0003e11`, `10^16 <= X <= 10^17` campaign on `k in {375, 600}`.
- `paper/main.tex`, `paper/references.bib` — Self-contained LaTeX manuscript.

## Build & Reproduce Verification

```bash
# Build portable CPU solver and Artin L-function singular series verifier
# (on macOS/Darwin, `make` also builds the optional `three_cubes_metal` target)
make three_cubes_cpu singular_series

# Build CUDA GPU engine (use GPU_ARCH=sm_86 for Ampere A10, GPU_ARCH=sm_89 for Ada L20)
make cuda GPU_ARCH=sm_89

# 1. Reproduce PNAS Table 1 calibration (0.000000 max error) & non-cube-free densities (Table 1)
./singular_series

# 2. Run unit tests & recover all 8 historical solutions up to 21 digits (Table 2)
./three_cubes_cpu --test

# 3. Run GPU verification & large-d window sweeps (NVIDIA GPU required)
./three_cubes_cuda --bench
./three_cubes_cuda --golden-sweep 600 100000000001 100100000000 10000000000000000 100000000000000000 0
```
