#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:  bash 10-prefix-reuse/run.sh
set -euo pipefail
CHAPTER=10-prefix-reuse
source lib.sh

run 01_radix_tree uv run python 10-prefix-reuse/01_radix_tree.py
run 02_hit_length uv run python 10-prefix-reuse/02_hit_length.py
run 03_order_tiny uv run python 10-prefix-reuse/03_order_tiny.py
run 04_replay uv run python 10-prefix-reuse/04_replay.py
run 05_retrieval uv run python 10-prefix-reuse/05_retrieval.py
