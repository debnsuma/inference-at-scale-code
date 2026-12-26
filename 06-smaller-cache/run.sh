#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:  bash 06-smaller-cache/run.sh
set -euo pipefail
CHAPTER=06-smaller-cache
source lib.sh

run 01_shared_heads uv run python 06-smaller-cache/01_shared_heads.py
run 02_real_model_heads uv run python 06-smaller-cache/02_real_model_heads.py
run 03_key_outliers uv run python 06-smaller-cache/03_key_outliers.py
run 04_quantise_cache uv run python 06-smaller-cache/04_quantise_cache.py
run 05_generate uv run python 06-smaller-cache/05_generate.py
run 06_capacity uv run python 06-smaller-cache/06_capacity.py
run 07_recurrent_state uv run python 06-smaller-cache/07_recurrent_state.py
