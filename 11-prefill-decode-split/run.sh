#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:
#   bash 11-prefill-decode-split/run.sh
set -euo pipefail
CHAPTER=11-prefill-decode-split
source lib.sh

run 01_two_phases uv run python 11-prefill-decode-split/01_two_phases.py
run 02_handoff uv run python 11-prefill-decode-split/02_handoff.py
run 03_transfer_time uv run python 11-prefill-decode-split/03_transfer_time.py
run 04_shrink_cache uv run python 11-prefill-decode-split/04_shrink_cache.py
run 05_split_vs_shared uv run python 11-prefill-decode-split/05_split_vs_shared.py
run 06_pool_ratio uv run python 11-prefill-decode-split/06_pool_ratio.py
