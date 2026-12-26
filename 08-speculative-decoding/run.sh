#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:
#   bash 08-speculative-decoding/run.sh
set -euo pipefail
CHAPTER=08-speculative-decoding
source lib.sh

run 01_verify_cost uv run python 08-speculative-decoding/01_verify_cost.py
run 02_greedy_speculative uv run python 08-speculative-decoding/02_greedy_speculative.py
run 03_sampling_exact uv run python 08-speculative-decoding/03_sampling_exact.py
run 04_speedup_sweep uv run python 08-speculative-decoding/04_speedup_sweep.py
run 05_prompt_lookup uv run python 08-speculative-decoding/05_prompt_lookup.py
run 06_busy_pass uv run python 08-speculative-decoding/06_busy_pass.py
