#!/usr/bin/env python3
"""
Reverse-Direction Campaign Orchestrator for 32-vCPU + NVIDIA L20 (sm_89) Spot Instance.
Uses the EXACT same 100M-divisor chunk grid as A10 (`d_lo = 2_130_000_001 + m * 100_000_000`),
iterating `m` from 4978 DOWNWARD (`500.03B -> ...`) to meet A10 in the middle with ZERO gap!
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

CHECKPOINT_FILE = "l20_checkpoint.json"
SOLUTIONS_FILE = "FOUND_SOLUTIONS.txt"
METRICS_LOG = "l20_metrics.jsonl"
STOP_FLOOR_FILE = "stop_d_floor.txt"  # Dynamically updated by patrol with A10's current d!


def reverse_stage_generator():
    base_d = 2_130_000_001
    step = 100_000_000
    x_lo = 10_000_000_000_000_000
    x_hi = 100_000_000_000_000_000

    # m = 4978 gives [499_930_000_001, 500_030_000_000], descending down to m = 0
    for m in range(4978, -1, -1):
        d_lo = base_d + m * step
        d_hi = d_lo + step - 1
        for k_hold in (600, 375):
            yield {
                "id": f"gold_k{k_hold}_d{d_lo}_{d_hi}_x1e16_1e17",
                "k": k_hold, "d_lo": d_lo, "d_hi": d_hi,
                "x_lo": x_lo, "x_hi": x_hi
            }


def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"completed": []}


def save_checkpoint(state):
    tmp = CHECKPOINT_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f)
    os.replace(tmp, CHECKPOINT_FILE)


def get_stop_floor():
    if os.path.exists(STOP_FLOOR_FILE):
        try:
            return int(open(STOP_FLOOR_FILE).read().strip())
        except Exception:
            return 60_000_000_000
    return 60_000_000_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./three_cubes_l20")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    state = load_checkpoint()
    done_set = set(state.get("completed", []))

    for st in reverse_stage_generator():
        sid = st["id"]
        if sid in done_set:
            continue
        if st["d_hi"] <= get_stop_floor():
            print(f"[{datetime.now().isoformat()}] MET A10 FRONTIER AT d={st['d_hi']}! ALL STAGES COMPLETE!", flush=True)
            open("MET_A10_COMPLETE.flag", "w").write(f"{datetime.now().isoformat()} met at {st['d_hi']}\n")
            break

        cmd = [
            args.bin, "--golden-sweep", str(st["k"]),
            str(st["d_lo"]), str(st["d_hi"]),
            str(st["x_lo"]), str(st["x_hi"]), str(args.gpu)
        ]
        ts = datetime.now().isoformat(timespec="seconds")
        print(f"[{ts}] Running {sid}: {' '.join(cmd)}", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.time() - t0

        if proc.returncode != 0:
            print(f"[ERROR] {sid} exited {proc.returncode}: {proc.stderr}", file=sys.stderr, flush=True)
            time.sleep(3)
            continue

        out = proc.stdout.strip()
        print(f"  -> {out}", flush=True)
        for line in out.splitlines():
            if "FOUND_SOLUTION" in line or "[SOLUTION" in line:
                banner = f"[{datetime.now().isoformat()}] STAGE={sid} :: {line}\n"
                print("\n" + "=" * 72 + "\n!!! BREAKTHROUGH SOLUTION DISCOVERED ON L20 !!!\n" + banner + "=" * 72 + "\n", flush=True)
                with open(SOLUTIONS_FILE, "a", encoding="utf-8") as sf:
                    sf.write(banner)

        with open(METRICS_LOG, "a", encoding="utf-8") as mf:
            mf.write(json.dumps({"ts": ts, "stage": sid, "elapsed_s": round(elapsed, 3), "output": out}) + "\n")

        done_set.add(sid)
        state["completed"].append(sid)
        save_checkpoint(state)


if __name__ == "__main__":
    main()
