#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:  bash 07-scheduling/run.sh
set -euo pipefail
CHAPTER=07-scheduling
source lib.sh

run 01_serving_loop uv run python 07-scheduling/01_serving_loop.py
run 02_stall uv run python 07-scheduling/02_stall.py
run 03_one_arrival uv run python 07-scheduling/03_one_arrival.py
run 04_policies uv run python 07-scheduling/04_policies.py
run 05_chunk_size uv run python 07-scheduling/05_chunk_size.py
run 06_queue_order uv run python 07-scheduling/06_queue_order.py
run 07_load uv run python 07-scheduling/07_load.py
