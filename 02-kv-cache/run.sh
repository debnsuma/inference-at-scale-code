#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:  bash 02-kv-cache/run.sh
set -euo pipefail
CHAPTER=02-kv-cache
source lib.sh

run 01_naive_loop uv run python 02-kv-cache/01_naive_loop.py
run 02_cache_equivalence uv run python 02-kv-cache/02_cache_equivalence.py
run 03_latency_benchmark uv run python 02-kv-cache/03_latency_benchmark.py
run 04_cache_memory uv run python 02-kv-cache/04_cache_memory.py
run 05_serving_capacity uv run python 02-kv-cache/05_serving_capacity.py
