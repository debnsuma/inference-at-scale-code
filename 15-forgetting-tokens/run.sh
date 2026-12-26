#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:
#   bash 15-forgetting-tokens/run.sh
set -euo pipefail
CHAPTER=15-forgetting-tokens
source lib.sh

run 01_drop_rows uv run python 15-forgetting-tokens/01_drop_rows.py
run 02_sliding_window uv run python 15-forgetting-tokens/02_sliding_window.py
run 03_eviction_rules uv run python 15-forgetting-tokens/03_eviction_rules.py
run 04_layers uv run python 15-forgetting-tokens/04_layers.py
run 05_cost uv run python 15-forgetting-tokens/05_cost.py
