#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:
#   bash 03-measuring-inference/run.sh
set -euo pipefail
CHAPTER=03-measuring-inference
source lib.sh

run 01_request_metrics uv run python 03-measuring-inference/01_request_metrics.py
run 02_machine_limits uv run python 03-measuring-inference/02_machine_limits.py
run 03_two_regimes uv run python 03-measuring-inference/03_two_regimes.py
run 04_decode_overhead uv run python 03-measuring-inference/04_decode_overhead.py
run 05_decode_parts uv run python 03-measuring-inference/05_decode_parts.py
run 06_batch_decode uv run python 03-measuring-inference/06_batch_decode.py
run 07_back_of_envelope uv run python 03-measuring-inference/07_back_of_envelope.py
