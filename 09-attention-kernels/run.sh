#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:
#   bash 09-attention-kernels/run.sh
set -euo pipefail
CHAPTER=09-attention-kernels
source lib.sh

run 01_online_softmax uv run python 09-attention-kernels/01_online_softmax.py
run 02_tiled_equals_plain uv run python 09-attention-kernels/02_tiled_equals_plain.py
run 03_memory_traffic uv run python 09-attention-kernels/03_memory_traffic.py
run 04_memory_and_time uv run python 09-attention-kernels/04_memory_and_time.py
run 05_paged_attention uv run python 09-attention-kernels/05_paged_attention.py
