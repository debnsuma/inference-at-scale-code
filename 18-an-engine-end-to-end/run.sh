#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:
#   bash 18-an-engine-end-to-end/run.sh
set -euo pipefail
CHAPTER=18-an-engine-end-to-end
source lib.sh

run 01_hello_engine uv run python 18-an-engine-end-to-end/01_hello_engine.py
run 02_step_by_step uv run python 18-an-engine-end-to-end/02_step_by_step.py
run 03_ladder uv run python 18-an-engine-end-to-end/03_ladder.py
run 04_knobs uv run python 18-an-engine-end-to-end/04_knobs.py
run 05_library_check uv run python 18-an-engine-end-to-end/05_library_check.py
