#!/usr/bin/env python3
"""
Standalone Python 3 verifier for the Heath-Brown--Booker--Sutherland singular series
and non-cube-free primitive densities rho_prim(k), rho_tot(k) (Section 2 of the paper).

Implements:
  - Proposition 2.1: Unramified local factors via Gauss's 4p = A^2 + 27B^2 (Cornacchia).
  - Theorem 2.2: Closed-form primitive and total p-adic factors at ramified and
    cube-divisible primes (p^3 | k and p = 3), cross-checked against direct mod-p^e
    residue convolution.
  - Section 2.1: Functional-equation Mellin series for L(1, rho_{K/Q}) and absolutely
    convergent Artin L-function renormalized Euler product, reproducing all 14 benchmark
    entries of Booker & Sutherland (PNAS 2021, Table 1) to six decimal places.
"""

import math
from typing import Dict, List, Tuple


SIGMA_INF = (math.gamma(1.0 / 3.0) ** 2) / (9.0 * math.gamma(2.0 / 3.0))


def sieve_primes(limit: int) -> List[int]:
    is_p = bytearray([1]) * (limit + 1)
    is_p[0] = is_p[1] = 0
    for i in range(2, math.isqrt(limit) + 1):
        if is_p[i]:
            is_p[i * i : limit + 1 : i] = bytearray(len(range(i * i, limit + 1, i)))
    return [i for i, v in enumerate(is_p) if v]


def gauss_cubic_A(p: int) -> int:
    """Solve 4p = A^2 + 27B^2 with A == 1 (mod 3) for prime p == 1 (mod 3)."""
    pm1_3 = (p - 1) // 3
    omega = 1
    g = 2
    while g < p:
        w = pow(g, pm1_3, p)
        if w != 1:
            omega = w
            break
        g += 1
    r = (2 * omega + 1) % p
    a, b = p, r
    limit = math.isqrt(p)
    while b > limit:
        a, b = b, a % b
    x0 = b
    y0 = math.isqrt((p - b * b) // 3)
    candidates = [
        (2 * x0, 2 * y0),
        (-x0 - 3 * y0, x0 - y0),
        (-x0 + 3 * y0, -x0 - y0),
    ]
    for u, v in candidates:
        if v % 3 == 0:
            return u if (u % 3 == 1) else -u
    raise RuntimeError(f"Failed to decompose 4*{p} = A^2 + 27*B^2")


def sigma_3_prim(n: int) -> float:
    r9 = n % 9
    if r9 in (0, 1, 8):
        return 2.0
    if r9 in (2, 7):
        return 1.0
    if r9 in (3, 6):
        return 1.0 / 3.0
    return 0.0


def sigma_p_closed(k: int, p: int, A_p: int, primitive_only: bool = True) -> float:
    """Closed-form local factor sigma_p^prim(k) or sigma_p^tot(k) (Prop. 2.1 & Thm. 2.2)."""
    vp = 0
    tmp = k
    while tmp % p == 0:
        vp += 1
        tmp //= p

    if p == 3:
        if primitive_only:
            return sigma_3_prim(k)
        m, _ = divmod(vp, 3)
        return 2.0 * m + sigma_3_prim(k // (27 ** m))

    if vp == 0:
        if p % 3 == 2:
            return 1.0
        np_val = (p * p + 6 * p - A_p) if pow(k, (p - 1) // 3, p) == 1 else (p * p - 3 * p - A_p)
        return np_val / float(p * p)

    # Tamely ramified p != 3, vp >= 1
    np_star_0 = (p * p - 1) if (p % 3 == 2) else (p * p + (p - 1) * A_p - 1)
    prim_val = np_star_0 / float(p * p)
    if primitive_only or vp < 3:
        return prim_val

    m, r = divmod(vp, 3)
    core_k = k // (p ** (3 * m))
    if r == 0:
        tail = sigma_p_closed(core_k, p, A_p, primitive_only=True)
    else:
        tail = prim_val
    return m * prim_val + tail


def count_mod_pe_primitive_and_total(k: int, p: int, e: int) -> Tuple[int, int]:
    """Direct residue-convolution check modulo p^e."""
    mod = p ** e
    cnt_all = [0] * mod
    cnt_div = [0] * mod
    for u in range(mod):
        r = pow(u, 3, mod)
        cnt_all[r] += 1
        if u % p == 0:
            cnt_div[r] += 1
    nz_all = [(r, c) for r, c in enumerate(cnt_all) if c]
    nz_div = [(r, c) for r, c in enumerate(cnt_div) if c]
    pair_all = [0] * mod
    pair_div = [0] * mod
    for r1, c1 in nz_all:
        for r2, c2 in nz_all:
            pair_all[(r1 + r2) % mod] += c1 * c2
    for r1, c1 in nz_div:
        for r2, c2 in nz_div:
            pair_div[(r1 + r2) % mod] += c1 * c2
    target = k % mod
    tot = sum(pair_all[(target - r3) % mod] * c3 for r3, c3 in nz_all)
    imp = sum(pair_div[(target - r3) % mod] * c3 for r3, c3 in nz_div)
    return tot, tot - imp


def expint_E1(x: float) -> float:
    """Exponential integral E_1(x) = int_x^inf e^{-t}/t dt for x > 0."""
    if x > 48.0:
        return 0.0
    if x < 1.0:
        euler_gamma = 0.5772156649015328606
        s = 0.0
        term = 1.0
        for idx in range(1, 100):
            term *= -x / idx
            add = term / idx
            s += add
            if abs(add) < 1e-18:
                break
        return -euler_gamma - math.log(x) - s
    tiny = 1e-30
    b = x + 1.0
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 200):
        a = -float(i * i)
        b += 2.0
        d = a * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + a / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return math.exp(-x) * h


def cubic_field_L1(k: int, alpha: float = 1.0) -> Tuple[int, int, bool, float]:
    """Decompose k = k0 * m^3 (k0 = a * b^2) and compute L(1, rho_{K/Q}) via Mellin series."""
    tmp = k
    a = 1
    b = 1
    d = 2
    while d * d <= tmp:
        if tmp % d == 0:
            e = 0
            while tmp % d == 0:
                tmp //= d
                e += 1
            if e % 3 == 1:
                a *= d
            elif e % 3 == 2:
                b *= d
        d += 1
    if tmp > 1:
        a *= tmp
    k0 = a * b * b
    ab = a * b
    tame3 = (ab % 3 != 0) and ((a * a - b * b) % 9 == 0)
    disc = (3 if tame3 else 27) * ab * ab

    cap_a = math.sqrt(disc) / (2.0 * math.pi)
    min_al = min(alpha, 1.0 / alpha)
    n_max = int(42.0 * cap_a / min_al) + 200

    spf = list(range(n_max + 1))
    for i in range(2, math.isqrt(n_max) + 1):
        if spf[i] == i:
            for j in range(i * i, n_max + 1, i):
                if spf[j] == j:
                    spf[j] = i

    an = [0] * (n_max + 1)
    an[1] = 1
    for n in range(2, n_max + 1):
        p = spf[n]
        m = 0
        rem = n
        while rem % p == 0:
            rem //= p
            m += 1
        if ab % p == 0:
            ap = 0
        elif p == 3:
            ap = 1 if tame3 else 0
        elif p % 3 == 2:
            ap = 1 if (m % 2 == 0) else 0
        else:
            if pow(k0, (p - 1) // 3, p) == 1:
                ap = m + 1
            else:
                r3 = m % 3
                ap = 1 if r3 == 0 else (-1 if r3 == 1 else 0)
        an[n] = an[rem] * ap

    lam1 = 0.0
    for n in range(1, n_max + 1):
        c = an[n]
        if c == 0:
            continue
        x1 = alpha * n / cap_a
        x2 = n / (alpha * cap_a)
        if x1 > 48.0 and x2 > 48.0:
            break
        e1 = (cap_a / n) * math.exp(-x1) if x1 < 52.0 else 0.0
        lam1 += c * (e1 + expint_E1(x2))
    return k0, ab, tame3, lam1 / cap_a


def local_L1_factor(k0: int, ab: int, tame3: bool, p: int) -> float:
    inv_p = 1.0 / p
    if ab % p == 0:
        return 1.0
    if p == 3:
        return 1.0 / (1.0 - inv_p) if tame3 else 1.0
    if p % 3 == 2:
        return 1.0 / (1.0 - inv_p * inv_p)
    if pow(k0, (p - 1) // 3, p) == 1:
        d = 1.0 - inv_p
        return 1.0 / (d * d)
    return 1.0 / (1.0 + inv_p + inv_p * inv_p)


def compute_rho(
    k: int, primes: List[int], prime_A: List[int], primitive_only: bool = True
) -> float:
    k0, ab, tame3, l1 = cubic_field_L1(k, 1.0)
    _, _, _, l1_chk = cubic_field_L1(k, 1.25)
    assert abs(l1 - l1_chk) < 1e-12, f"Mellin split check failed for k={k}: {l1} vs {l1_chk}"

    renorm_prod = 1.0
    for p, A_p in zip(primes, prime_A):
        sp = sigma_p_closed(k, p, A_p, primitive_only=primitive_only)
        lp = local_L1_factor(k0, ab, tame3, p)
        renorm_prod *= sp / (lp * lp * lp)
    return SIGMA_INF * (l1 ** 3) * renorm_prod


def verify_local_theorems() -> None:
    for k in (3, 75, 135, 192, 375, 600):
        for p in (2, 3, 5, 7, 13):
            A_p = gauss_cubic_A(p) if (p % 3 == 1) else 0
            vp = 0
            tmp = k
            while tmp % p == 0:
                vp += 1
                tmp //= p
            e_prim = 2 if p == 3 else 1
            e_tot = 3 * (vp // 3) + 3
            _, prim_cnt = count_mod_pe_primitive_and_total(k, p, e_prim)
            tot_cnt, _ = count_mod_pe_primitive_and_total(k, p, e_tot)
            got_prim = sigma_p_closed(k, p, A_p, primitive_only=True)
            got_tot = sigma_p_closed(k, p, A_p, primitive_only=False)
            assert abs(got_prim - prim_cnt / float(p ** (2 * e_prim))) < 1e-12
            assert abs(got_tot - tot_cnt / float(p ** (2 * e_tot))) < 1e-12


def main() -> None:
    verify_local_theorems()
    p_max = 2000000
    primes = sieve_primes(p_max)
    prime_A = [gauss_cubic_A(p) if (p % 3 == 1) else 0 for p in primes]

    pnas_ref: Dict[int, float] = {
        3: 0.061052, 33: 0.088833, 42: 0.113449, 114: 0.058459,
        165: 0.039636, 390: 0.032935, 579: 0.050838, 627: 0.129565,
        633: 0.079660, 732: 0.063137, 795: 0.089491, 906: 0.049745,
        921: 0.044142, 975: 0.038722,
    }
    print(f"=== PNAS 2021 Table 1 Verification (P = {p_max:,}, {len(primes):,} primes) ===")
    for k, ref in pnas_ref.items():
        val = compute_rho(k, primes, prime_A, primitive_only=True)
        diff = abs(round(val, 6) - ref)
        assert abs(val - ref) < 5e-7, f"Mismatch on k={k}: {val:.7f} vs {ref:.6f}"
        print(f"  k={k:3d}: computed={val:.6f} | PNAS={ref:.6f} | |diff|={diff:.6f}")

    targets = [627, 600, 633, 732, 375, 114, 192, 921, 975, 390]
    print("\n=== Primitive & Total Heuristic Densities (Table 1) ===")
    print(f"{'k':>4s} | {'rho_prim':>10s} | {'rho_tot':>10s} | {'E_prim[10^16,10^17]':>19s} | {'tot/prim':>10s}")
    print("-" * 66)
    for k in targets:
        rp = compute_rho(k, primes, prime_A, primitive_only=True)
        rt = compute_rho(k, primes, prime_A, primitive_only=False)
        print(f"{k:4d} | {rp:10.6f} | {rt:10.6f} | {rp * math.log(10.0):19.4f} | {rt / rp:10.6f}")


if __name__ == "__main__":
    main()
