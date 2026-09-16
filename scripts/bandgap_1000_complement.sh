#!/usr/bin/env bash
# Take rl-mt-r9-200's mt_bandgap track from 800 to 1000 samples (2026-09-16).
#
# WHY. PLaID++ reports band-gap conditioning as S.U.N.-and-in-bin crystals per
# 1,000 samples. The existing track is 100 prompts x 8 = 800, so the current
# headline (31.2 per 1000) is 25 unanimous hits scaled by 1.25 — an
# extrapolation into a number everyone else reports as a count.
#
# HOW. Generate prompts 100..124 of the SAME eval set (--row-offset 100, so not
# one prompt is repeated: get_eval_dataset slices in order and never shuffles),
# append them to the existing track, and re-judge ALL 1000 in ONE pass.
# The single pass is not an optimisation: `unique` in S.U.N. means "no
# StructureMatcher match WITHIN the batch" (evals/judge.py), so judging the two
# halves separately and adding the counts would miss cross-half duplicates and
# overcount discoveries.
#
# Only mt_bandgap is touched. mt_id / mt_ood / mt_bulk keep their 800 rollouts
# and their judged JSON; the protocol stamp does not change (--n-prompts and
# --row-offset are manifest fields, not protocol fields), so every other model
# in RESULTS.md stays comparable.
#
# RUN THIS ON A BRANCH THAT HAS 14c39d5 ("results: property-conditioned evals
# ...") — on plain main, results/rl-mt-r9-200/raw/mt_bulk.json is absent and the
# rebuilt report silently drops the bulk table.
#
# GPU layout (all 8 free at launch):
#   3        vLLM (generation only; freed before judging). NOT 0: an intermittent
#            co-tenant took 7.8 GB there mid-launch on 2026-09-16, which is more
#            than the headroom left by --gpu-mem-util 0.85 (34.8 of 40 GB).
#   7        band-gap head (<1 GB, stays up — judging needs it too)
#   5,6,7    equflashv2 x6, two per card (reward at rollout time, REF at judge time)
#   2,3,4    orb-mpa x3   |  0,1,4  esen x3   (held-out judges, after vLLM exits)
#
# Cost: ~55 min generation (1 GPU) + ~110 min judging. Log: runs/eval/bg1000.log
set -u
cd /share/edc/home/aamayuelasfernandez/mat-rl
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export XDG_CACHE_HOME=/share/edc/home/aamayuelasfernandez/.cache
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm
export TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/torchinductor
export TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton

PY=.venv/bin/python
A=rl-mt-r9-200                 # the run being extended
B=rl-mt-r9-200-bg25            # the complement lane (prompts 100..124)
MODEL=runs/rl/qwen35_mt_prop_r9/weights/step_200
LOG=runs/eval/bg1000.log
say() { echo "[bg1000 $(date '+%F %T')] $*" | tee -a "$LOG"; }

mkdir -p runs/eval
say "start: $A mt_bandgap 800 -> 1000"

# ---------------------------------------------------------------------------
# 0. preconditions. Every one of these is a way this merge silently corrupts a
#    track that judge.py would then happily score.
$PY - "$A" "$B" <<'EOF' || exit 1
import json, sys
from pathlib import Path
a, b = sys.argv[1], sys.argv[2]
tdir = Path("runs/eval") / a / "mt_bandgap"
files = sorted(tdir.glob("evals/*/*/results.jsonl"))
assert len(files) == 1, f"{tdir}: expected 1 results.jsonl, found {len(files)}"
n = sum(1 for line in open(files[0]) if line.strip())
assert n == 800, f"{files[0]}: expected 800 rollouts, found {n} (already merged?)"
assert not (files[0].parent / "results.jsonl.pre1000.bak").exists(), "backup exists — already merged once"
assert not Path("runs/eval", b).exists(), f"runs/eval/{b} already exists — pick another lane name"
m = json.loads((Path("runs/eval") / a / "manifest.json").read_text())
e = m["tracks"]["mt_bandgap"]
assert e["status"] == "ok" and e["rollouts"] == 800, e
# The extra rollouts must be generated the way the first 800 were, or they are
# not samples from the same policy behaviour.
assert m.get("xml_reasoning") is False, f"first 800 used xml_reasoning={m.get('xml_reasoning')}"
assert m.get("thinking") is True, f"first 800 used thinking={m.get('thinking')}"
assert m["model"] == "runs/rl/qwen35_mt_prop_r9/weights/step_200", m["model"]
if not Path("results", a, "raw", "mt_bulk.json").exists():
    print("  WARNING results/%s/raw/mt_bulk.json missing — is 14c39d5 in this branch?" % a)
print("  preconditions OK: 800 rollouts, xml_reasoning=off, thinking=on")
EOF
say "preconditions OK"

# ---------------------------------------------------------------------------
# 1. fleet. Band-gap head FIRST so it is resident before equflashv2's startup
#    capacity probe sizes its batcher around the GPU (scripts/run_mlip_servers.sh).
#    The memory scaler keeps a co-tenant replica from claiming the whole card.
bash scripts/run_mlip_servers.sh --backends bandgap --gpus 7 || { say "FAIL: bandgap server"; exit 1; }
MATRL_EQUFLASHV2_MAX_MEMORY_SCALER=5000 MLIP_REPLICA_PORT_BASE=8400 \
  bash scripts/run_mlip_servers.sh --backends equflashv2 --replicas 6 --gpus 7,7,6,6,5,5 \
  || { say "FAIL: equflashv2 replicas"; exit 1; }
$PY evals/run.py fleet | tee -a "$LOG"

# ---------------------------------------------------------------------------
# 2. the complement lane: 25 prompts x 8 = 200 rollouts, prompts 100..124.
#    --no-xml-reasoning matches the first 800 (asserted above).
say "generating $B (25 prompts x 8, eval rows 100..124)"
$PY evals/run.py generate "$B" --model "$MODEL" \
    --tracks bandgap --lineage mt --n-prompts 25 --row-offset 100 \
    --no-xml-reasoning --gpus 3 --vllm-port 8313 >> "$LOG" 2>&1 \
  || { say "FAIL: generation (see runs/eval/$B/generate.log)"; exit 1; }
say "generation done"

# ---------------------------------------------------------------------------
# 3. merge into the main track, then fix up the manifest.
$PY - "$A" "$B" <<'EOF' || { echo "FAIL: merge"; exit 1; }
import json, shutil, sys
from collections import Counter
from pathlib import Path
a, b = sys.argv[1], sys.argv[2]

def one(run):
    fs = sorted((Path("runs/eval") / run / "mt_bandgap").glob("evals/*/*/results.jsonl"))
    assert len(fs) == 1, f"{run}: {len(fs)} results.jsonl"
    return fs[0]

fa, fb = one(a), one(b)
rows_b = [json.loads(l) for l in open(fb) if l.strip()]
assert len(rows_b) == 200, f"complement lane has {len(rows_b)} rollouts, expected 200"

# The lane numbers its prompts 0..24 from its own (offset) dataset; shift them
# onto the pooled set's coordinates so the 1000 rows carry 125 distinct ids.
ids = {r["example_id"] for r in rows_b}
assert ids == set(range(25)), f"unexpected example_ids {sorted(ids)[:5]}..."
for r in rows_b:
    r["example_id"] += 100

# Rows 100..124 of the eval set are wide 11 / moderate 10 / low 4 -> x8.
bins = Counter(json.loads(r["info"])["band_gap_bin"] if isinstance(r["info"], str)
               else r["info"]["band_gap_bin"] for r in rows_b)
assert bins == Counter({"wide": 88, "moderate": 80, "low": 32}), f"bin mix {dict(bins)} — wrong rows?"

shutil.copy(fa, fa.parent / "results.jsonl.pre1000.bak")
with open(fa, "a") as fh:
    for r in rows_b:
        fh.write(json.dumps(r) + "\n")
total = sum(1 for l in open(fa) if l.strip())
assert total == 1000, total

mp = Path("runs/eval") / a / "manifest.json"
m = json.loads(mp.read_text())
mb = json.loads((Path("runs/eval") / b / "manifest.json").read_text())
assert m["protocol"]["digest"] == mb["protocol"]["digest"], "protocol digests differ"
assert m["model"] == mb["model"], "models differ"
e = m["tracks"]["mt_bandgap"]
e.update({
    "rollouts": total,
    "n_prompts": 125,
    "rollouts_per_prompt": 8,
    "row_offset": 0,
    "wall_s": round(e["wall_s"] + mb["tracks"]["mt_bandgap"]["wall_s"], 1),
    "complemented_by": f"{b} (eval rows 100..124, +200 rollouts)",
})
mp.write_text(json.dumps(m, indent=2))
print(f"  merged: {total} rollouts, {len(set(r['example_id'] for r in rows_b)) + 100} distinct prompts")
print("  pooled bin mix: wide 456 / moderate 424 / low 120")
EOF
say "merged $B into $A/mt_bandgap (1000 rollouts)"

# ---------------------------------------------------------------------------
# 4. held-out judges on the GPUs the vLLM freed, then re-judge the pooled 1000.
MLIP_REPLICA_PORT_BASE=8410 bash scripts/run_mlip_servers.sh --backends orb-mpa --replicas 3 --gpus 4,3,2 \
  && say "orb-mpa x3 up" || say "WARN: orb-mpa replicas failed; judging with what is up"
MLIP_REPLICA_PORT_BASE=8420 bash scripts/run_mlip_servers.sh --backends esen --replicas 3 --gpus 1,0,4 \
  && say "esen x3 up" || say "WARN: esen replicas failed; judging with what is up"
$PY evals/run.py fleet | tee -a "$LOG"

say "judging $A mt_bandgap (1000, --force)"
$PY evals/run.py judge "$A" --tracks bandgap --lineage mt --force --no-report \
    >> runs/eval/"$A"/judge_bandgap_1000.stdout 2>&1 \
  || { say "FAIL: judge (servers left up for a retry; see runs/eval/$A/judge.log)"; exit 1; }
$PY evals/run.py report && say "report rebuilt — results/RESULTS.md"

$PY - "$A" <<'EOF'
import json, sys
d = json.load(open(f"results/{sys.argv[1]}/raw/mt_bandgap.json"))
c = (d.get("consensus") or {}).get("property") or {}
print(f"  n={d['n']}  unanimous SUN-and-hit={c.get('sun_hits_unanimous')} "
      f"(was 25 of 800)  per-1000={c.get('sun_hits_unanimous_per_1000')} (was 31.2, extrapolated)")
EOF

# ---------------------------------------------------------------------------
# 5. free the GPUs (po is shared).
for p in $(pgrep -u "$(id -u)" -f "local_mlip_serve[r].py|band_gap_serve[r].py"); do kill "$p" 2>/dev/null; done
sleep 15
pkill -9 -u "$(id -u)" -f "local_mlip_serve[r].py|band_gap_serve[r].py" 2>/dev/null
say "DONE; GPUs: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ';')"
