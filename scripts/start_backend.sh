#!/usr/bin/env bash
set -euo pipefail
export CORTEXROUTE_EXECUTION_MODE=simulation
uv run uvicorn cortexroute.api.app:create_app --factory --host 127.0.0.1 --port 8000
