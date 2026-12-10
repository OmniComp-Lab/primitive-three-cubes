#!/usr/bin/env bash
set -euo pipefail

export PATH="/usr/local/cuda/bin:$PATH"
WORKDIR="/mnt/workspace/three_cubes"
mkdir -p "$WORKDIR"
tar -xzf /tmp/three_cubes_src.tar.gz -C "$WORKDIR"
cd "$WORKDIR"

echo "=== [Remote 1] System & Compiler Info ==="
lscpu | grep -E "Model name|CPU\(s\):" || true
nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
nvcc --version | tail -n 2
g++ --version | head -n 1

echo ""
echo "=== [Remote 2] Compiling Ampere sm_86 CUDA & x86_64 CPU Binaries ==="
nvcc -O3 -std=c++17 -arch=sm_86 -Xptxas="-v" -Xcompiler "-O3 -march=native -pthread" src/cuda_sieve.cu -o three_cubes_cuda
g++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra src/main.cpp -o three_cubes_cpu
g++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra src/singular_series.cpp -o singular_series

echo ""
echo "=== [Remote 3] Running NVIDIA A10 21-Digit Verification & Throughput Benchmark ==="
./three_cubes_cuda --bench

echo ""
echo "=== [Remote 4] Launching Persistent Checkpointed Campaign on A10 GPU ==="
pkill -f "run_campaign.py" || true
nohup python3 -u scripts/run_campaign.py --bin ./three_cubes_cuda --gpu 0 > campaign.log 2>&1 < /dev/null &
CAMPAIGN_PID=$!
echo "Launched run_campaign.py with PID=$CAMPAIGN_PID in $WORKDIR"
sleep 4
ps -fp "$CAMPAIGN_PID" || true
nvidia-smi --query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu --format=csv
echo "--- Initial campaign.log ---"
cat campaign.log || true
