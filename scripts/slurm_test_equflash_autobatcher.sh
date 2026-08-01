#!/usr/bin/env bash
#SBATCH --job-name=matrl-mlip-ab
#SBATCH --account=bhoc-delta-gpu
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00
#SBATCH --output=runs/slurm-mlip-autobatcher-%j.log

set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:?submit this job from the mat-rl repository root}"
cd "$REPO"
mkdir -p runs/mlip-autobatcher-h200

export MLIP_ENV_ROOT="$REPO/.mlip-envs-delta"
export MLIP_RUN_DIR="$REPO/runs/mlip-autobatcher-h200/job-${SLURM_JOB_ID}"
export MATRL_CLUSTER_CACHE_ROOT="$REPO/.cluster-cache/delta"
export HF_HOME="$MATRL_CLUSTER_CACHE_ROOT/huggingface"
export MATRL_CUDA126_HOME="$MATRL_CLUSTER_CACHE_ROOT/cuda126-build"
export MATRL_GCC12_HOME="$MATRL_CLUSTER_CACHE_ROOT/gcc12-build"
export MATRL_TORCH_CUDA_ARCH_LIST=9.0
export MATRL_FLASH_CUDA_ARCH_LIST=90
export MATRL_EQUFLASHV2_PROBE_ON_STARTUP=1
export MATRL_MLIP_SERVER_RELAX_MAX_BATCH=512
unset MATRL_EQUFLASHV2_MAX_MEMORY_SCALER

PLAID_COMMIT=9ac91f07a263594bbaef1574efbf483a98152f0c
PLAID_DATA="$MATRL_CLUSTER_CACHE_ROOT/plaid-data/train.csv"
mkdir -p "$(dirname "$PLAID_DATA")"
if [ ! -s "$PLAID_DATA" ]; then
  curl -fL --retry 3 \
    "https://raw.githubusercontent.com/andaero/PLaID/$PLAID_COMMIT/data/basic/train.csv" \
    -o "$PLAID_DATA"
fi

echo "== GPU =="
nvidia-smi --query-gpu=index,name,memory.total,memory.free,driver_version --format=csv

bash scripts/run_mlip_servers.sh --train-only --gpus 0
trap 'bash scripts/run_mlip_servers.sh --train-only --stop || true' EXIT

echo "== startup health/stats =="
curl -sf http://127.0.0.1:8300/health
curl -sf http://127.0.0.1:8300/stats

"$MLIP_ENV_ROOT/equflashv2/bin/python" - <<'PY'
import csv
import json
import time
import urllib.request

base = "http://127.0.0.1:8300"
source = ".cluster-cache/delta/plaid-data/train.csv"
cifs = []
material_ids = []
with open(source, newline="") as handle:
    for row in csv.DictReader(handle):
        cif = row.get("cif")
        if not cif:
            continue
        cifs.append(cif)
        material_ids.append(row.get("material_id"))
        if len(cifs) == 1000:
            break
if len(cifs) != 1000:
    raise SystemExit(f"expected 1000 PLaID structures, found {len(cifs)}")
print("DATASET=" + json.dumps({
    "source": "https://github.com/andaero/PLaID",
    "commit": "9ac91f07a263594bbaef1574efbf483a98152f0c",
    "csv": "data/basic/train.csv",
    "structures": len(cifs),
    "unique_material_ids": len(set(material_ids)),
    "first_material_id": material_ids[0],
    "last_material_id": material_ids[-1],
}))

def get(path):
    with urllib.request.urlopen(base + path, timeout=30) as response:
        return json.load(response)

def post(path, payload, timeout=1800):
    request = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)

print("AUTOBATCHER_BEFORE=" + json.dumps(get("/stats").get("autobatcher")))
for size in (1, 32, 128, 256, 512, 1000):
    batch = cifs[:size]
    started = time.monotonic()
    result = post("/relax", {"cifs": batch, "steps": 5, "fmax": 0.1})
    elapsed = time.monotonic() - started
    ok = sum(value is not None for value in result.get("energies_ev", []))
    print("SWEEP=" + json.dumps({
        "worklist": size,
        "elapsed_s": round(elapsed, 3),
        "ok": ok,
        "failed": size - ok,
        "batched": result.get("batched"),
        "batch_split_retries": result.get("batch_split_retries"),
        "serial_fallbacks": result.get("serial_fallbacks"),
        "batch_error": (result.get("errors") or {}).get("__batch__"),
    }))
    print("STATS=" + json.dumps(get("/stats")))

print("AUTOBATCHER_AFTER=" + json.dumps(get("/stats").get("autobatcher")))
PY

echo "== final GPU state =="
nvidia-smi --query-compute-apps=pid,used_memory --format=csv
curl -sf http://127.0.0.1:8300/stats
echo "== server log tail =="
tail -100 "$MLIP_RUN_DIR/equflashv2.log"
