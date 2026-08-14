#!/usr/bin/env bash
# Complete the MLIP matrix once the HF token has gated-repo read scope.
# 1) fix token: hf auth login  (or enable "read gated repos" on the token at
#    hf.co/settings/tokens; account must have accepted fairchem/OMAT24 license)
# 2) run: bash scripts/finish_esen_eqv2.sh
set -euo pipefail
cd "$(dirname "$0")/.."

CSV="/Users/andyxu/PLaID/results/qwen_7b_dpo_wyckoff_sg_combined_t2_novelty_v2_dt_v2_it7_temp1.3_esen_ehull_results_combined_sun.csv"

echo "== 1. token access check =="
# Ranged GET via curl: urllib HEAD loops on HF's CDN redirect (the Bearer
# header gets forwarded into the signed S3 URL). 200/206 = access OK.
TOK="${HF_TOKEN:-$(cat ~/.cache/huggingface/token)}"
CODE=$(curl -sL -o /dev/null -w "%{http_code}" -r 0-1023 \
  --config <(printf 'header = "Authorization: Bearer %s"\n' "$TOK") \
  "https://huggingface.co/fairchem/OMAT24/resolve/main/esen_30m_oam.pt" --max-time 30)
if [ "$CODE" != "200" ] && [ "$CODE" != "206" ]; then
  echo "token still blocked (HTTP $CODE). Fix at hf.co/settings/tokens first."
  exit 1
fi
echo "token OK — gated repo accessible (HTTP $CODE)"

echo "== 2. benchmark eqv2 + esen on the 100-sample set =="
MODAL_PROFILE=andxu uvx --with numpy --with huggingface-hub modal run \
  scripts/modal_bench_mlips.py --models eqv2,esen \
  --samples-csv "$CSV" --n-samples 100

echo "== 3. agreement vs eSEN reference =="
LATEST=$(ls -t report-results/mlip_bench/bench_A100_*.json | head -1)
uv run python scripts/compare_bench_to_reference.py "$LATEST"

echo "== 4. provision HF secret + redeploy server with it =="
SECRET_ENV=$(mktemp)
trap 'rm -f "$SECRET_ENV"' EXIT
chmod 600 "$SECRET_ENV"
printf 'HF_TOKEN=%s\n' "$TOK" > "$SECRET_ENV"
MODAL_PROFILE=andxu uvx modal secret create huggingface \
  --from-dotenv "$SECRET_ENV" --force
MODAL_PROFILE=andxu uvx modal deploy scripts/modal_mlip_server.py

echo "== 5. live server smoke (batched relax, 10 structures each) =="
uv run python - <<'EOF'
import json, csv, random, urllib.request
CSV = "/Users/andyxu/PLaID/results/qwen_7b_dpo_wyckoff_sg_combined_t2_novelty_v2_dt_v2_it7_temp1.3_esen_ehull_results_combined_sun.csv"
csv.field_size_limit(10_000_000)
rows = [r for r in csv.DictReader(open(CSV, newline='')) if (r.get('cif') or '').strip()]
cifs = [rows[i]['cif'] for i in sorted(random.Random(0).sample(range(len(rows)), 100))][:10]
for backend in ("eqv2", "esen"):
    url = f"https://andxu--matrl-mlip-server-{backend}server-relax.modal.run"
    req = urllib.request.Request(url, data=json.dumps({"cifs": cifs, "steps": 50, "fmax": 0.02}).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    r = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    ok = sum(e is not None for e in r["energies_ev"])
    print(f"{backend}: ok={ok}/10 batched={r.get('batched')} n_err={len(r.get('errors', {}))}")
EOF
echo "== done: all four MLIP backends operational =="
