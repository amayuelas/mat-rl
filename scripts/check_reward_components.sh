#!/usr/bin/env bash
# Verify every reward component actually COMPUTES before a long RL run.
#
#   bash scripts/check_reward_components.sh            # all components
#   bash scripts/check_reward_components.sh --quiet    # exit code only
#
# WHY THIS EXISTS
# ---------------
# Every reward component in this project fails SOFTLY. A broken one logs a
# warning per rollout and contributes nothing; the run trains happily on a
# degraded signal and finishes looking perfectly healthy. Two independent
# instances of this were found on 2026-09-06, both after the fact:
#
#   * bulk_modulus_target_reward: "elastic fit failed: No module named
#     'atomistics'" — 2143 failures in the 4B r9 run (the one published to
#     HF), 654 in r9b, 377 in the 9B. `atomistics` is declared in mat-rl's
#     pyproject, but the ENV SERVER runs from prime-rl-upgrade's venv, where
#     it had never been installed. The bulk-modulus reward had therefore
#     never worked, in any RL run this project has done.
#   * band_gap_target_reward: "CUDA error: out of memory" — the band-gap head
#     shared a GPU with equflashv2, which grew to 39.9/40 GiB and starved it.
#     The head still answered /health; it just OOMed on every prediction.
#
# The lesson in both: /health is not evidence. Only a real computation is.
# This script does real computations.
#
# Wire it into any RL launcher's preflight. It costs seconds; the failures it
# catches cost days.
set -uo pipefail
# Paths derive from the script location so the same file works on the old
# cluster (/share/edc) and on Delta (/projects/bhoc); PRIME_RL_ROOT overrides.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PRIME="${PRIME_RL_ROOT:-$(dirname "$REPO")/prime-rl-upgrade}"
UV="${UV:-$HOME/.uv-latest/uv}"; [ -x "$UV" ] || UV="$REPO/.mlip-envs-delta/.uv-bootstrap/bin/uv"
QUIET="${1:-}"
cd "$REPO"
rc=0
say(){ [ "$QUIET" = "--quiet" ] || echo "$*"; }

# --- 1. elastic fit (bulk modulus) in the venv the ENV SERVER uses ----------
# Checking mat-rl's venv here would give a false pass — that is the exact
# mistake that hid this for three runs.
if "$PRIME/.venv/bin/python" -c "from atomistics.workflows import ElasticMatrixWorkflow" 2>/dev/null; then
  say "  OK   bulk-modulus: atomistics/ElasticMatrixWorkflow importable in the prime-rl venv"
else
  say "  FAIL bulk-modulus: atomistics NOT importable in $PRIME/.venv"
  say "       fix: $UV pip install --no-config --python $PRIME/.venv/bin/python --no-deps 'atomistics>=0.3.8'"
  say "       (--no-deps: its deps are already present; a full install can move torch)"
  rc=1
fi

# --- 2. MLIP reward server: a FINITE energy, not merely HTTP 200 ------------
MLIP_PORT="${MATRL_MLIP_PORT:-8300}"
if curl -sf --max-time 5 "http://127.0.0.1:$MLIP_PORT/health" >/dev/null 2>&1; then
  if .venv/bin/python - "$MLIP_PORT" <<'PY' >/dev/null 2>&1
import json, sys, urllib.request
from pymatgen.core import Lattice, Structure
cif = Structure(Lattice.cubic(4.2), ["Na","Cl"], [[0,0,0],[0.5,0.5,0.5]]).to(fmt="cif")
b = json.dumps({"cifs":[cif], "steps":20, "fmax":0.1}).encode()
r = json.load(urllib.request.urlopen(urllib.request.Request(
    f"http://127.0.0.1:{sys.argv[1]}/relax", data=b,
    headers={"Content-Type":"application/json"}), timeout=300))
e = (r.get("energies_ev") or [None])[0]
raise SystemExit(0 if (e is not None and e == e) else 1)
PY
  then say "  OK   stability: MLIP :$MLIP_PORT returned a finite relaxed energy"
  else say "  FAIL stability: MLIP :$MLIP_PORT is up but returned no finite energy"; rc=1
  fi
else
  say "  SKIP stability: no MLIP server on :$MLIP_PORT (start it before the run)"
fi

# --- 3. band-gap head: a real prediction, not /health -----------------------
BG_URL="${MATRL_BAND_GAP_URL:-http://127.0.0.1:8306/band_gap}"
BG_HEALTH="${BG_URL%/band_gap}/health"
if curl -sf --max-time 5 "$BG_HEALTH" >/dev/null 2>&1; then
  if .venv/bin/python - "$BG_URL" <<'PY' >/dev/null 2>&1
import json, sys, urllib.request
from pymatgen.core import Lattice, Structure
cif = Structure(Lattice.cubic(5.43), ["Si","Si"], [[0,0,0],[0.25,0.25,0.25]]).to(fmt="cif")
b = json.dumps({"cifs":[cif]}).encode()
r = json.load(urllib.request.urlopen(urllib.request.Request(
    sys.argv[1], data=b, headers={"Content-Type":"application/json"}), timeout=180))
g = (r.get("band_gaps_ev") or [None])[0]
raise SystemExit(0 if (g is not None and g == g) else 1)
PY
  then say "  OK   band-gap: server returned a real prediction"
  else say "  FAIL band-gap: server is up but OOMs/errors on prediction (co-located with a greedy neighbour?)"; rc=1
  fi
else
  say "  SKIP band-gap: no server at $BG_HEALTH"
fi

# Round 11: second-opinion MLIP (MATRL_MLIP2_SCORE_URL). When set, the stability
# reward uses the worse of two hull energies; if this server cannot score, the
# rubric silently falls back to the engine alone — exactly the degraded-signal
# case this script exists to catch.
M2_URL="${MATRL_MLIP2_SCORE_URL:-}"
if [ -n "$M2_URL" ]; then
  M2_HEALTH="${M2_URL%/score}/health"
  if curl -sf --max-time 5 "$M2_HEALTH" >/dev/null 2>&1; then
    if .venv/bin/python - "$M2_URL" "${MATRL_MLIP2_EXPECT_BACKEND:-orb-mpa}" <<'PY' >/dev/null 2>&1
import json, sys, urllib.request
from pymatgen.core import Lattice, Structure
url, expect = sys.argv[1], sys.argv[2]
h = json.load(urllib.request.urlopen(url[: -len("/score")] + "/health", timeout=30))
if h.get("backend") != expect:
    raise SystemExit(f"backend {h.get('backend')!r} != {expect!r}")
cif = Structure(Lattice.cubic(4.2), ["Na","Cl"], [[0,0,0],[0.5,0.5,0.5]]).to(fmt="cif")
b = json.dumps({"cifs":[cif]}).encode()
r = json.load(urllib.request.urlopen(urllib.request.Request(
    url, data=b, headers={"Content-Type":"application/json"}), timeout=300))
e = (r.get("energies_ev") or [None])[0]
raise SystemExit(0 if (e is not None and e == e) else 1)
PY
    then say "  OK   second-opinion MLIP: $M2_URL serves ${MATRL_MLIP2_EXPECT_BACKEND:-orb-mpa} and returned a finite energy"
    else say "  FAIL second-opinion MLIP: $M2_URL is up but wrong backend or no finite energy"; rc=1
    fi
  else
    say "  FAIL second-opinion MLIP: MATRL_MLIP2_SCORE_URL set but no server at $M2_HEALTH"; rc=1
  fi
fi
[ "$rc" -eq 0 ] && say "reward components OK" || say "REWARD COMPONENTS DEGRADED — a run started now trains on a partial signal"
exit $rc
