#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:  bash 01-introduction/run.sh
set -euo pipefail
CHAPTER=01-introduction
source lib.sh

run 01_first_generation uv run python 01-introduction/01_first_generation.py
run 02_prefill_vs_decode uv run python 01-introduction/02_prefill_vs_decode.py
