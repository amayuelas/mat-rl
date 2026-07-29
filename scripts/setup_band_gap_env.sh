#!/usr/bin/env bash
# Build the isolated venv for the band-gap surrogate (matgl MEGNet).
#
# The application eval (lead-free perovskite discovery; see README
# "Application: lead-free perovskites") scores band gaps with matgl's
# pretrained MEGNet-BandGap-mfi-MP-2019.4.1. matgl pins its own torch, which
# must not touch the training venv — same isolation pattern as the MLIP
# backends. Verified install: matgl 4.0.3 / torch 2.13 (2026-07).
#
# Usage:
#   bash scripts/setup_band_gap_env.sh
#
# The venv lands in $MLIP_ENV_ROOT/bandgap (default <repo>/.mlip-envs — on
# /share when the repo is; see CLAUDE.md). scripts/pb_free_perovskite_eval.py
# finds it there, or via MATRL_BANDGAP_PYTHON.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_ROOT="${MLIP_ENV_ROOT:-$REPO_ROOT/.mlip-envs}"
ENV_DIR="$ENV_ROOT/bandgap"
mkdir -p "$ENV_ROOT"

echo "==> creating venv $ENV_DIR (python 3.11)"
uv venv --python 3.11 "$ENV_DIR"
uv pip install --python "$ENV_DIR/bin/python" matgl pymatgen

cat <<EOF

==> done: $ENV_DIR

Smoke test (downloads the pretrained model to \$HF_HOME on first use):

  export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
  $ENV_DIR/bin/python -c "
import matgl, torch
m = matgl.load_model('MEGNet-BandGap-mfi-MP-2019.4.1')
from pymatgen.core import Lattice, Structure
s = Structure.from_spacegroup(225, Lattice.cubic(5.64), ['Na','Cl'], [[0,0,0],[0.5,0,0]])
print('NaCl PBE gap:', float(m.predict_structure(s, state_attr=torch.tensor([0]))), 'eV  (expect ~5.0)')"
EOF
