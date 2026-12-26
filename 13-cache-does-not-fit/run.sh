#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:  bash 13-cache-does-not-fit/run.sh
set -euo pipefail
CHAPTER=13-cache-does-not-fit
source lib.sh

run 01_pool_runs_dry uv run python 13-cache-does-not-fit/01_pool_runs_dry.py
run 02_same_answer uv run python 13-cache-does-not-fit/02_same_answer.py
run 03_recompute_or_swap uv run python 13-cache-does-not-fit/03_recompute_or_swap.py
run 04_overload uv run python 13-cache-does-not-fit/04_overload.py
run 05_headroom uv run python 13-cache-does-not-fit/05_headroom.py
run 06_offload uv run python 13-cache-does-not-fit/06_offload.py
