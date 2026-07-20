# Runbook: DFT certification (how to run it correctly)

Hard-won 2026-07-17. The science is robust; the plumbing bites. Follow this
exactly and it works first time.

## Invocation rules (every failure we hit came from breaking one)

1. **Always** `cd /share/edc/home/aamayuelasfernandez/mat-rl` first, and set
   `PYTHONPATH=/share/edc/home/aamayuelasfernandez/mat-rl`. `import matrl`
   fails ("No module named 'matrl'") in detached subshells otherwise.
2. **Always** use the venv's ABSOLUTE python:
   `/share/edc/home/aamayuelasfernandez/.venv/bin/python` (repo `.venv`).
   Never a bare `python`.
3. `timeout` ordering: `timeout <secs> "$PY" scripts/dft_calibrate.py ...`.
   `timeout scripts/...` → "Permission denied" (treats the .py as the command).
4. Wrap multi-job launches in a WRITTEN script file (bash /tmp/x.sh), not an
   inline compound command — inline backgrounding across the harness lost cwd
   and produced overlapping/duplicate launches.
5. Put a wall-clock guard on every extract/QE job (`timeout 9000`) — MT
   extracts and large QE cells hang indefinitely otherwise (cost us ~18h once).
6. QE binaries: `/share/edc/home/aamayuelasfernandez/qe-env/bin` (pw.x, mpirun).

## Stage 0 — validate the ruler (do once per DFT-settings change)

```
python scripts/validate_eval_method.py build --out report-results/validation
python scripts/dft_calibrate.py dft          report-results/validation --jobs 10 --cores 8
python scripts/dft_calibrate.py selfconsistent report-results/validation --jobs 8  --cores 8
python scripts/validate_eval_method.py score report-results/validation
```
- MUST run `dft` BEFORE `selfconsistent` (selfconsistent reuses the
  candidates' own vc-relax runs; alone it skips every material).
- PASS bar: FN=0 (never call a known-stable material unstable) AND high
  agreement. Our run: 16/16, FN=0. If it fails, fix the method — do NOT
  certify candidates with a broken ruler.
- Large/magnetic competitor cells (Ba-Ti-O ~60-74 atoms, Fe2O3) are the slow
  tail; they gate only 1-2 validation materials — drop them if needed, the
  verdict holds on the rest.

## Stage 1 — extract claimed discoveries (GPU, per track)

One process per track, one GPU each. **Drop `--mace`** for MT tracks: the
per-candidate MACE relax is what times them out, and it's only an
informational column — DFT is the real judge. CHGNet stability is enough to
identify the S.U.N. candidates.

```
CHGNET_DEVICE=cuda:$i MACE_DEVICE=cuda:$i timeout 9000 "$PY" \
  scripts/dft_calibrate.py extract <lineage>:runs/<evaldir>/<track> \
  --limit 20 --out report-results/calib_rl/<lineage>_<track>
```
Manifest at `<out>/_manifest.json` = success. MT extracts are the slow/flaky
ones (replay tool transcripts + relax every candidate); ST are quick.
After a kill, stray `Verifiers::EnvWorker` procs squat GPU-7 ~1.2GB — clear
them before relaunch.

## Stage 2 — stratified selection (~50)

```
python scripts/select_certification_set.py report-results/calib_rl \
  --n 50 --out report-results/calib_rl/certify50
```
Priority-orders the QE queue (MT-drifted, MT-uncond, ST-conditional first) so
a preliminary verdict lands early.

## Stage 3 — certify (self-consistent QE, the real verdict)

```
python scripts/dft_calibrate.py dft           report-results/calib_rl/certify50 --jobs 8 --cores 8
python scripts/dft_calibrate.py selfconsistent report-results/calib_rl/certify50 --jobs 8 --cores 8
```
Then compute precision = fraction with DFT e_hull <= 0.1, broken out by
stratum. ~8-14h wall clock; runs alongside anything GPU-bound (it's CPU-only).

## Resilience design (the systemic fix — why launches no longer crash)

Both `stage_dft` and `stage_selfconsistent` wrap EACH candidate in
try/except: a failure prints `SKIPPED (<error>)`, increments a skip counter,
and the batch runs to completion. This is the backstop that makes the
pipeline safe to launch unattended — no single pathological structure, hull
quirk, or formatting edge case can kill a multi-hour run. Individual guards
below stay as first-line handling; the isolation is what guarantees a result.
Check the tail of `_dft.log` / `_sc.log` for `(N/M candidates skipped)`.

## Known-good numbers / gotchas (all now caught by the isolation backstop too)

- pymatgen `get_decomposition` raises "No valid decomposition found" on
  on-hull compositions (CaF2, Cu3Au, HfCoBi) — patched in BOTH stages: fall
  back to chemsys stable entries / clamp. `get_e_above_hull(allow_negative
  =False)` raises on ground-state candidates (~-1e-8) — clamp to 0.
- Summary prints tolerate None (MACE column absent when extracted w/o --mace).
- `relax_and_score_all` (extract): pathological-cell guard + 90s/structure
  cap — MT extracts otherwise run past their timeout on a few spinning cells.
- Per-structure prototype match (`fit_anonymous`) can take hours on
  novelty-dense output — 20s cap in metrics/sun.py (timeout = not-new-proto).
- Large/magnetic QE cells (60-74 atom Ba-Ti-O, Fe2O3) are the slow tail;
  `run_qe` has a 4h per-job timeout.
