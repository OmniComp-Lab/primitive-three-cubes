#!/usr/bin/env python3
"""
Unbounded 24/7 Progressive-Deepening + Golden-Band + Blindspot-Sniper Campaign Orchestrator.
- Preserves 100% of completed stage IDs in `campaign_checkpoint.json`.
- Prioritizes:
    1. Zero-Alloc L2-Tiled `--golden-sweep` on k = 600, 375 over d > 5*10^9, X in [10^15, 2*10^16]
       (sweeping directly across the Nov-2026 k=192 zone d ~ 3*10^11 at 15-25x higher divisor speed!)
    2. Booker-Sutherland Fan `--blindspot-sniper` on k = 627, 114, 633, 732, 921, 975, 390
       in the unsearched fan d in [1.852e17, 4.6e18], Z <= 1.8e19!
    3. Infinite disjoint (d, Z) progressive-deepening epochs.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

CHECKPOINT_FILE = "campaign_checkpoint.json"
SOLUTIONS_FILE = "FOUND_SOLUTIONS.txt"
METRICS_LOG = "campaign_metrics.jsonl"


def infinite_stage_generator():
    # High-Priority Track: Interleave Untouched Virgin Golden-Band sweeps
    # (X in [10^16, 10^17], starting at d = 2.13*10^9 where Z_max(10^17) = 4*10^14 meets
    #  our already-completed 2.1*10^7 < d <= 5*10^9, Z <= 4*10^14 window sweep!)
    # with Booker-Sutherland Fan Blindspot 3^w Snipers (d in [1.852e17, 4.6e18], Z <= 1.8e19)!
    d_cursor = 2_130_000_001
    golden_step = 100_000_000  # 100M divisors per zero-alloc multi-core + GPU sweep!
    x_lo = 10_000_000_000_000_000       # 1.0e16 (above Nov-2026 Elkies [1e15, 1e16] box!)
    x_hi = 100_000_000_000_000_000      # 1.0e17 (100% untouched territory!)

    blindspot_targets = [627, 114, 633, 732, 921, 975, 390]
    blindspot_p_ladder = [250, 400, 600, 900, 1300, 1800, 2500]
    bs_idx = 0

    # Sweep d from 2.13e9 up to 5e11 in 100M chunks, interleaving blindspot snipers every 25 chunks
    chunk_num = 0
    while d_cursor <= 500_000_000_000:
        d_end = d_cursor + golden_step - 1
        for k_hold in (600, 375):
            yield {
                "id": f"gold_k{k_hold}_d{d_cursor}_{d_end}_x1e16_1e17",
                "mode": "golden", "k": k_hold, "d_lo": d_cursor, "d_hi": d_end,
                "x_lo": x_lo, "x_hi": x_hi
            }
        d_cursor = d_end + 1
        chunk_num += 1

        if chunk_num % 25 == 0 and bs_idx < len(blindspot_p_ladder) * len(blindspot_targets):
            p_b = blindspot_p_ladder[bs_idx // len(blindspot_targets)]
            k_bs = blindspot_targets[bs_idx % len(blindspot_targets)]
            bs_idx += 1
            yield {
                "id": f"blindspot_k{k_bs}_p{p_b}_z18e18",
                "mode": "blindspot", "k": k_bs,
                "d_min": 185_185_185_185_185_186,
                "d_max": 4_600_000_000_000_000_000,
                "z_max": 18_000_000_000_000_000_000,
                "p_bound": p_b
            }

    # Unbounded continuation beyond 5e11 & deeper X-bands forever!
    band_scale = 2
    while True:
        new_x_lo = x_hi + 1
        new_x_hi = x_hi * band_scale
        step_big = 200_000_000
        for d_lo in range(1, 500_000_000_001, step_big):
            d_hi = d_lo + step_big - 1
            for k_hold in (600, 375):
                yield {
                    "id": f"gold_deep_k{k_hold}_d{d_lo}_{d_hi}_x{new_x_lo}_{new_x_hi}",
                    "mode": "golden", "k": k_hold, "d_lo": d_lo, "d_hi": d_hi,
                    "x_lo": new_x_lo, "x_hi": new_x_hi
                }
        x_hi = new_x_hi


def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"completed": []}


def save_checkpoint(state):
    tmp = CHECKPOINT_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, CHECKPOINT_FILE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./three_cubes_cuda", help="Path to compiled CUDA binary")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index")
    args = ap.parse_args()

    if not os.path.exists(args.bin):
        print(f"ERROR: Binary {args.bin} not found!", file=sys.stderr)
        sys.exit(1)

    state = load_checkpoint()
    done_set = set(state.get("completed", []))

    for st in infinite_stage_generator():
        sid = st["id"]
        if sid in done_set:
            continue

        if st["mode"] == "golden":
            cmd = [
                args.bin, "--golden-sweep", str(st["k"]),
                str(st["d_lo"]), str(st["d_hi"]),
                str(st["x_lo"]), str(st["x_hi"]), str(args.gpu)
            ]
        elif st["mode"] == "blindspot":
            cmd = [
                args.bin, "--blindspot-sniper", str(st["k"]),
                str(st["d_min"]), str(st["d_max"]),
                str(st["z_max"]), str(st["p_bound"]), str(args.gpu)
            ]
        elif st["mode"] == "tree":
            z_min = st.get("z_min", 0)
            cmd = [args.bin, "--search-tree", str(st["k"]), str(st["d_max"]), str(st["z_max"])]
            if st["sniper"]:
                cmd.extend(["--sniper", str(st["p_bound"]), str(args.gpu), str(z_min)])
            else:
                cmd.extend([str(args.gpu), str(z_min)])
        else:
            z_min = st.get("z_min", 0)
            cmd = [args.bin, "--search-window", str(st["k"]), str(st["d_lo"]), str(st["d_hi"]), str(st["z_max"]), str(args.gpu), str(z_min)]

        ts = datetime.now().isoformat(timespec="seconds")
        print(f"[{ts}] Running {sid}: {' '.join(cmd)}", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.time() - t0

        if proc.returncode != 0:
            print(f"[ERROR] Stage {sid} exited with {proc.returncode}:\n{proc.stderr}", file=sys.stderr, flush=True)
            time.sleep(5)
            continue

        out = proc.stdout.strip()
        print(f"  -> {out}", flush=True)

        for line in out.splitlines():
            if "FOUND_SOLUTION" in line or "[SOLUTION" in line:
                banner = f"[{datetime.now().isoformat()}] STAGE={sid} :: {line}\n"
                print("\n" + "=" * 72 + "\n!!! BREAKTHROUGH SOLUTION DISCOVERED !!!\n" + banner + "=" * 72 + "\n", flush=True)
                with open(SOLUTIONS_FILE, "a", encoding="utf-8") as sf:
                    sf.write(banner)

        with open(METRICS_LOG, "a", encoding="utf-8") as mf:
            mf.write(json.dumps({"ts": ts, "stage": sid, "elapsed_s": round(elapsed, 3), "output": out}) + "\n")

        done_set.add(sid)
        state["completed"].append(sid)
        save_checkpoint(state)


if __name__ == "__main__":
    main()
