#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:
#   bash 12-multi-gpu-serving/run.sh
set -euo pipefail
CHAPTER=12-multi-gpu-serving
source lib.sh

run 01_one_gpu uv run python $CHAPTER/01_one_gpu.py
run 02_replicas uv run python $CHAPTER/02_replicas.py
run 03_layer_split uv run python $CHAPTER/03_layer_split.py
for n in 1 2 4 8; do
    run 04_tensor_parallel_g$n uv run torchrun --nproc_per_node=$n $CHAPTER/04_tensor_parallel.py
done
run 05_expert_placement uv run python $CHAPTER/05_expert_placement.py
