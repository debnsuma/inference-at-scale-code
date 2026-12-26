#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:  bash 04-batching/run.sh
set -euo pipefail
CHAPTER=04-batching
source lib.sh

run 01_step_vs_batch uv run python 04-batching/01_step_vs_batch.py
run 02_padding_and_masks uv run python 04-batching/02_padding_and_masks.py
run 03_static_waste uv run python 04-batching/03_static_waste.py
run 04_slot_timeline uv run python 04-batching/04_slot_timeline.py
run 05_workload_replay uv run python 04-batching/05_workload_replay.py
run 06_batch_size uv run python 04-batching/06_batch_size.py
