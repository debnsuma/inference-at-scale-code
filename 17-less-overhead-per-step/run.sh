#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:
#   bash 17-less-overhead-per-step/run.sh
set -euo pipefail
CHAPTER=17-less-overhead-per-step
source lib.sh

run 01_fusion uv run python 17-less-overhead-per-step/01_fusion.py
run 02_static_step uv run python 17-less-overhead-per-step/02_static_step.py
run 03_compile uv run python 17-less-overhead-per-step/03_compile.py
run 04_cuda_graph uv run python 17-less-overhead-per-step/04_cuda_graph.py
run 05_batch_sweep uv run python 17-less-overhead-per-step/05_batch_sweep.py
run 06_shape_change uv run python 17-less-overhead-per-step/06_shape_change.py
run 07_cache_layout uv run python 17-less-overhead-per-step/07_cache_layout.py
