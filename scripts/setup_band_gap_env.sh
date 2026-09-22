#!/usr/bin/env bash
# Build the isolated MatterSim environment used by the band-gap HTTP service.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_ROOT="${MLIP_ENV_ROOT:-$REPO_ROOT/.mlip-envs}"
ENV_DIR="$ENV_ROOT/mattersim"

mkdir -p "$ENV_ROOT"
uv venv --python 3.11 "$ENV_DIR"
uv pip install --python "$ENV_DIR/bin/python" \
  "mattersim>=1.2.3" fastapi uvicorn

cat <<EOF

MatterSim environment created at $ENV_DIR

Start the service with:
  $ENV_DIR/bin/python scripts/band_gap_server.py --host 127.0.0.1 --port 8306 --device cuda

Then check:
  curl -s http://127.0.0.1:8306/health
EOF
