#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:
#   bash 16-choosing-the-next-token/run.sh
set -euo pipefail
CHAPTER=16-choosing-the-next-token
source lib.sh

run 01_distributions uv run python 16-choosing-the-next-token/01_distributions.py
run 02_generate uv run python 16-choosing-the-next-token/02_generate.py
run 03_sampler_cost uv run python 16-choosing-the-next-token/03_sampler_cost.py
run 04_beam_search uv run python 16-choosing-the-next-token/04_beam_search.py
run 05_constrained_output uv run python 16-choosing-the-next-token/05_constrained_output.py
