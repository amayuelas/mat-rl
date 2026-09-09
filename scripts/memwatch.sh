#!/usr/bin/env bash
# Per-process-family host RSS, sampled every N seconds, to find what LEAKS.
#
#   setsid bash scripts/memwatch.sh &      # -> runs/memwatch.tsv
#   sort -k1,1 runs/memwatch.tsv | awk ... # see bottom for a quick reader
#
# WHY: the 9B RL run died five times to the host OOM killer. Every kill took a
# trainer rank at ~41 GiB RSS — a constant, not a leak — while host `available`
# fell from ~136 GiB to zero over ~7 h. The trainer is the largest process, so
# it is what the kernel shoots; it is not necessarily what is growing. This
# logs each family separately so the grower is identified from data, not
# guessed. Families: trainer ranks, orchestrator, vLLM, env workers, MLIP and
# band-gap servers, everything-else.
INTERVAL="${MEMWATCH_INTERVAL:-300}"
OUT=/share/edc/home/aamayuelasfernandez/mat-rl/runs/memwatch.tsv
[ -s "$OUT" ] || printf "ts\tfamily\tprocs\trss_gb\n" > "$OUT"
fam(){  # classify a command line
  case "$1" in
    *PRIME-RL::Train*|*prime_rl.trainer*) echo trainer;;
    *prime_rl.orchestrator*|*Orchestrator*) echo orchestrator;;
    *VLLM::*|*vllm*|*EngineCore*|*ApiServer*) echo vllm;;
    *matrl*env*|*env_server*|*Verifiers::*|*Env*) echo env;;
    *local_mlip_server*) echo mlip;;
    *band_gap_server*) echo bandgap;;
    *) echo other;;
  esac
}
while true; do
  ts=$(date '+%F %T')
  declare -A rss=() cnt=()
  while read -r pid r cmd; do
    f=$(fam "$cmd"); rss[$f]=$(( ${rss[$f]:-0} + r )); cnt[$f]=$(( ${cnt[$f]:-0} + 1 ))
  done < <(ps -eo pid,rss,cmd --no-headers -u "$USER" | awk '$2 > 100000')   # >100 MB only
  for f in "${!rss[@]}"; do
    printf "%s\t%s\t%d\t%.1f\n" "$ts" "$f" "${cnt[$f]}" "$(echo "${rss[$f]} / 1048576" | bc -l)" >> "$OUT"
  done
  printf "%s\tAVAILABLE\t0\t%s\n" "$ts" "$(free -g | awk 'NR==2{print $7}')" >> "$OUT"
  unset rss cnt
  sleep "$INTERVAL"
done
# quick reader:  awk -F'\t' '$2=="orchestrator"||$2=="env"||$2=="AVAILABLE"{print $1,$2,$4}' runs/memwatch.tsv
