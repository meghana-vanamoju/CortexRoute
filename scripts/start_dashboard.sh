#!/usr/bin/env bash
set -euo pipefail
export CORTEXROUTE_DASHBOARD_URL=${CORTEXROUTE_DASHBOARD_URL:-http://127.0.0.1:8000}
uv run streamlit run src/cortexroute/dashboard/app.py --server.address 127.0.0.1 --server.port 8501
