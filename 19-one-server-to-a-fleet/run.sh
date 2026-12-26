#!/usr/bin/env bash
# Runs every script of this chapter, from the repository root:
#   bash 19-one-server-to-a-fleet/run.sh
set -euo pipefail
CHAPTER=19-one-server-to-a-fleet
source lib.sh

run 01_one_replica uv run python 19-one-server-to-a-fleet/01_one_replica.py
run 02_routing uv run python 19-one-server-to-a-fleet/02_routing.py
run 02b_routing_settings uv run python 19-one-server-to-a-fleet/02b_routing_settings.py
run 03_admission uv run python 19-one-server-to-a-fleet/03_admission.py
run 04_scale_out uv run python 19-one-server-to-a-fleet/04_scale_out.py
run 05_autoscale uv run python 19-one-server-to-a-fleet/05_autoscale.py
run 06_capacity_cost uv run python 19-one-server-to-a-fleet/06_capacity_cost.py
