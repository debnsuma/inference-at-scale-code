#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:  bash 05-cache-memory/run.sh
set -euo pipefail
CHAPTER=05-cache-memory
source lib.sh

run 01_slab_waste uv run python 05-cache-memory/01_slab_waste.py
run 02_paged_equivalence uv run python 05-cache-memory/02_paged_equivalence.py
run 03_slab_vs_paged uv run python 05-cache-memory/03_slab_vs_paged.py
run 04_serve_real_tokens uv run python 05-cache-memory/04_serve_real_tokens.py
run 05_prefix_sharing uv run python 05-cache-memory/05_prefix_sharing.py
run 06_block_size uv run python 05-cache-memory/06_block_size.py
run 07_prefix_index uv run python 05-cache-memory/07_prefix_index.py
