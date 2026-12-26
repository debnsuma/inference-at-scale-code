#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:  bash 14-smaller-weights/run.sh
set -euo pipefail
CHAPTER=14-smaller-weights
source lib.sh

run 01_one_matrix uv run python 14-smaller-weights/01_one_matrix.py
run 02_number_formats uv run python 14-smaller-weights/02_number_formats.py
run 03_whole_model uv run python 14-smaller-weights/03_whole_model.py
run 04_calibrate uv run python 14-smaller-weights/04_calibrate.py
run 05_memory_and_speed uv run python 14-smaller-weights/05_memory_and_speed.py
run 06_activations uv run python 14-smaller-weights/06_activations.py
run 07_train_with_rounding uv run python 14-smaller-weights/07_train_with_rounding.py
