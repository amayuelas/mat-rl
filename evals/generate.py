"""Stage 1 — generate rollouts for the selected tracks.

One vLLM server (local mode) or one API endpoint, then ``vf-eval`` once per
track, sequentially, into ``runs/eval/<name>/<track>/``. Every child runs in
its own process group and is recorded in ``runs/eval/<name>/pgids`` so
``run.py stop`` can tear the whole tree down (an orphaned vf-eval keeps its
GPU and keeps WRITING into the output tree, which is the silent failure that
motivated most of the checks in ``preflight``).

A track is verified as soon as it finishes: exactly one results.jsonl and at
least MIN_ROLLOUT_FRAC of the expected rollouts, else it is marked failed in
the manifest and judge.py refuses it.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from evals import fleet as fleet_mod
from evals.protocol import REPO, Protocol
from evals.tracks import Track

RUNS_ROOT = REPO / "runs" / "eval"
HF_HOME = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
VF_EVAL = REPO / ".venv" / "bin" / "vf-eval"
# vLLM lives in the prime-rl venv, not the matrl one (conflicting pins).
VLLM = Path(
    os.environ.get(
        "MATRL_VLLM_BIN",
        str(Path(os.environ.get("PRIME_RL_ROOT") or REPO.parent / "prime-rl") / ".venv" / "bin" / "vllm"),
    )
)
MIN_ROLLOUT_FRAC = 0.9
VLLM_MAX_MODEL_LEN = 32768
VLLM_STARTUP_TIMEOUT_S = 900
PHASE_DIAGRAM = REPO / "data" / "2023-02-07-ppd-mp.pkl.gz"

MODES = ("local", "gemini", "api", "openrouter")


def run_dir(name: str) -> Path:
    return RUNS_ROOT / name


def manifest_path(name: str) -> Path:
    return run_dir(name) / "manifest.json"


def read_manifest(name: str) -> dict[str, Any]:
    p = manifest_path(name)
    if not p.is_file():
        raise SystemExit(f"no manifest at {p} — was `run.py generate {name}` run?")
    return json.loads(p.read_text())


def write_manifest(name: str, data: dict[str, Any]) -> None:
    manifest_path(name).write_text(json.dumps(data, indent=2))


def results_files(track_dir: Path) -> list[Path]:
    return sorted(track_dir.glob("evals/*/*/results.jsonl"))


def count_rollouts(track_dir: Path) -> tuple[int, int]:
    """(n results.jsonl files, total rollouts across them)."""
    files = results_files(track_dir)
    n = 0
    for f in files:
        with open(f) as fh:
            n += sum(1 for line in fh if line.strip())
    return len(files), n


# ---------------------------------------------------------------------------
# preflight


@dataclass
class Preflight:
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    fleet: dict[str, list[fleet_mod.Server]] = field(default_factory=dict)

    def ok(self) -> bool:
        return not self.problems


def _heartbeat_timeout_s() -> int | None:
    code = (
        "from verifiers.serve.server.env_router import EnvRouter\n"
        "r=EnvRouter.__new__(EnvRouter); EnvRouter.__init__(r,'x')\n"
        "print(int(r.worker_heartbeat_timeout))"
    )
    try:
        out = subprocess.run(
            [str(REPO / ".venv" / "bin" / "python"), "-c", code],
            capture_output=True, text=True, timeout=120, check=False,
        )
        return int(out.stdout.strip())
    except Exception:  # noqa: BLE001
        return None


def _orphans() -> int:
    n = 0
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                cmd = fh.read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "snapshot" in cmd:
            continue
        if "vf-eval" in cmd or "EnvWorker" in cmd:
            n += 1
    return n


def preflight(
    name: str, tracks: list[Track], mode: str, protocol: Protocol, *, resume: bool
) -> Preflight:
    """Every check maps to an incident that was silent without it."""
    pf = Preflight()
    add = pf.problems.append

    if not PHASE_DIAGRAM.is_file():
        add(f"missing frozen MP phase diagram {PHASE_DIAGRAM} (scripts/download_mp_phase_diagram.py)")

    hb = _heartbeat_timeout_s()
    if hb is None or hb < 300:
        add(f"verifiers worker_heartbeat_timeout={hb}s (<300): MT workers get killed mid-rollout, silently")
    else:
        pf.notes.append(f"heartbeat timeout {hb}s")

    orphans = _orphans()
    if orphans:
        add(f"{orphans} orphaned vf-eval/EnvWorker processes alive — they steal GPUs and write into the output tree; kill them first")

    # A run dir counts as "used" once it holds a manifest or a track dir; the
    # launcher's own generate.log / pgids do not (--detach creates them first).
    d = run_dir(name)
    used = d.exists() and (
        manifest_path(name).is_file() or any(p.is_dir() for p in d.iterdir())
    )
    if used and not resume:
        add(f"{d} already holds a run — pick another name, delete it, or pass --resume to skip finished tracks")

    env_file = REPO / ".env"
    env_text = env_file.read_text() if env_file.is_file() else ""
    if "MP_API_KEY" not in env_text and not os.environ.get("MP_API_KEY"):
        add("MP_API_KEY missing (.env) — the environment refuses to load without it")
    if mode == "gemini" and "GEMINI_API_KEY" not in env_text and not os.environ.get("GEMINI_API_KEY"):
        add("GEMINI_API_KEY missing from .env")
    if mode == "api" and "OPENAI_API_KEY" not in env_text and not os.environ.get("OPENAI_API_KEY"):
        add("OPENAI_API_KEY missing from .env")
    if mode == "openrouter" and "OPENROUTER_API_KEY" not in env_text and not os.environ.get("OPENROUTER_API_KEY"):
        add("OPENROUTER_API_KEY missing from .env")

    if mode == "local":
        if not VLLM.is_file():
            add(f"vLLM binary not found at {VLLM} (set MATRL_VLLM_BIN)")
    if not VF_EVAL.is_file():
        add(f"vf-eval not found at {VF_EVAL}")

    pf.fleet = fleet_mod.discover()
    reward = protocol.judges.reference
    if not pf.fleet.get(reward):
        add(f"no {reward} server up (rollout-time reward) — bash scripts/run_mlip_servers.sh --backends {reward}")
    if any(t.needs_band_gap_server for t in tracks) and not fleet_mod.band_gap_server(pf.fleet):
        add("bandgap tracks selected but no band-gap server up — bash scripts/run_mlip_servers.sh --backends bandgap")
    return pf


# ---------------------------------------------------------------------------
# vLLM


def _wait_http(url: str, timeout_s: float, needle: str | None, proc: subprocess.Popen | None) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:  # noqa: S310
                body = resp.read().decode()
            if needle is None or needle in body:
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5)
    return False


def start_vllm(model: str, gpus: str, port: int, log: Path, mem_util: float) -> subprocess.Popen:
    tp = len([g for g in gpus.split(",") if g.strip()])
    cmd = [
        str(VLLM), "serve", model,
        "--served-model-name", "eval-model",
        "--port", str(port),
        "--max-model-len", str(VLLM_MAX_MODEL_LEN),
        "--gpu-memory-utilization", str(mem_util),
        "--reasoning-parser", "qwen3",
        "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
    ]
    if tp > 1:
        cmd += ["--tensor-parallel-size", str(tp)]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpus, "HF_HOME": HF_HOME}
    proc = subprocess.Popen(  # noqa: S603
        cmd, env=env, stdout=open(log, "ab"), stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return proc


# ---------------------------------------------------------------------------
# generation


def rollout_env(
    fleet: dict[str, list[fleet_mod.Server]], protocol: Protocol, *, xml_reasoning: bool = True
) -> dict[str, str]:
    """Environment the vf-eval children run with: reward + band-gap routing."""
    reward = protocol.judges.reference
    servers = fleet.get(reward) or []
    env = {
        **os.environ,
        "HF_HOME": HF_HOME,
        "CHGNET_DEVICE": "cpu",
        "MACE_DEVICE": "cpu",
        # Whether the multi-turn system prompt demands literal <reasoning> XML
        # (the Gemini-era workaround). Models trained r8+ reason in the native
        # think channel and were trained with this OFF; evaluating them with it
        # on makes them reason twice. Must match how the model was trained.
        "MATRL_XML_REASONING": "1" if xml_reasoning else "0",
        # Rollout-time reward = the training reward, fanned over every replica.
        "MATRL_MLIP_SCORE_URL": servers[0].score_url,
        "MATRL_MLIP_RELAX_URL": fleet_mod.relax_url_list(servers),
        "MATRL_MLIP_EXPECT_BACKEND": reward,
    }
    bg = fleet_mod.band_gap_server(fleet)
    if bg:
        env["MATRL_BAND_GAP_URL"] = f"{bg.base_url}/band_gap"
    return env


def vf_eval_cmd(
    track: Track, *, model_id: str, base_url: str, key_var: str, out_dir: Path,
    protocol: Protocol, mode: str, thinking: bool,
    n_prompts: int | None = None, max_concurrent: int | None = None,
    sampling_args: dict | None = None,
) -> list[str]:
    s = protocol.sampling
    max_tokens = s.max_tokens if mode == "local" else s.max_tokens_api
    cmd = [
        str(VF_EVAL), track.env_id,
        "-m", model_id, "-b", base_url, "-k", key_var,
        "-n", str(n_prompts or s.n_prompts), "-r", str(s.rollouts_per_prompt),
        "--max-tokens", str(max_tokens),
        "--save-results", "--disable-tui",
        "--output-dir", str(out_dir),
        "-a", json.dumps(track.env_args),
    ]
    if max_concurrent:
        cmd += ["-c", str(max_concurrent)]
    elif mode != "local":
        # A rate-limited rollout is a LOST rollout, not a slow one.
        cmd += ["-c", str(s.max_concurrency_api)]
    sa: dict = {}
    if mode == "local" and not thinking:
        sa["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    # Per-run extras (e.g. an API model's reasoning cap). extra_body is merged
    # one level deep so they compose with the thinking switch above.
    for k, v in (sampling_args or {}).items():
        sa[k] = {**sa.get(k, {}), **v} if k == "extra_body" else v
    if sa:
        cmd += ["--sampling-args", json.dumps(sa)]
    return cmd


def generate(
    name: str,
    *,
    model: str,
    mode: str,
    tracks: list[Track],
    protocol: Protocol,
    gpus: str = "0",
    vllm_port: int = 8313,
    mem_util: float = 0.85,
    thinking: bool = True,
    xml_reasoning: bool = True,
    n_prompts: int | None = None,
    row_offset: int = 0,
    max_concurrent: int | None = None,
    sampling_args: dict | None = None,
    max_turns: int | None = None,
    env_overrides: dict | None = None,
    resume: bool = False,
    log=print,
) -> int:
    """Run every track; return the number of FAILED tracks."""
    if mode not in MODES:
        raise SystemExit(f"mode must be one of {MODES}")
    pf = preflight(name, tracks, mode, protocol, resume=resume)
    log("=== preflight ===")
    for n in pf.notes:
        log(f"  {n}")
    log("  fleet:\n" + fleet_mod.describe(pf.fleet))
    for p in pf.problems:
        log(f"  FAIL {p}")
    if not pf.ok():
        raise SystemExit("preflight failed — nothing launched")

    d = run_dir(name)
    d.mkdir(parents=True, exist_ok=True)
    pgids = d / "pgids"
    manifest = read_manifest(name) if (resume and manifest_path(name).is_file()) else {
        "name": name, "model": model, "mode": mode,
        "protocol": protocol.stamp(), "started": datetime.now().isoformat(timespec="seconds"),
        "tracks": {},
    }
    manifest["model"] = model
    manifest["mode"] = mode
    manifest["thinking"] = thinking
    manifest["xml_reasoning"] = xml_reasoning
    manifest["n_prompts"] = n_prompts or protocol.sampling.n_prompts
    manifest["rollouts_per_prompt"] = protocol.sampling.rollouts_per_prompt
    manifest["max_concurrent"] = max_concurrent
    manifest["sampling_args"] = sampling_args
    # Deviations from the protocol's episode budget / env arguments (turn-limit
    # ablation). Also stamped per track below, next to the env_args they changed.
    manifest["max_turns"] = max_turns
    manifest["env_overrides"] = env_overrides
    write_manifest(name, manifest)

    if mode != "local":
        # API keys live in .env; the local venv autoloads it via `import
        # matrl`, but vf-eval's -k lookup needs them in the process env.
        for line in (REPO / ".env").read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

    vllm: subprocess.Popen | None = None
    try:
        if mode == "local":
            log(f"=== vLLM: {model} on GPU(s) {gpus} :{vllm_port} ===")
            vllm = start_vllm(model, gpus, vllm_port, d / f"vllm_{vllm_port}.log", mem_util)
            with open(pgids, "a") as fh:
                fh.write(f"{os.getpgid(vllm.pid)} vllm\n")
            if not _wait_http(f"http://localhost:{vllm_port}/v1/models", VLLM_STARTUP_TIMEOUT_S, "eval-model", vllm):
                raise SystemExit(f"vLLM never came up — see {d / f'vllm_{vllm_port}.log'}")
            log("  vLLM up")
            model_id, base_url, key_var = "eval-model", f"http://localhost:{vllm_port}/v1", "DUMMY_KEY"
            os.environ["DUMMY_KEY"] = "local"
        elif mode == "gemini":
            model_id, base_url, key_var = model, "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"
        elif mode == "openrouter":
            model_id, base_url, key_var = model, "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"
        else:
            model_id, base_url, key_var = model, "https://api.openai.com/v1", "OPENAI_API_KEY"

        expected = (n_prompts or protocol.sampling.n_prompts) * protocol.sampling.rollouts_per_prompt
        failed = 0
        for track in tracks:
            entry = manifest["tracks"].get(track.name, {})
            if resume and entry.get("status") == "ok":
                log(f"  skip {track.name} (already complete)")
                continue
            # Re-discover the fleet per track: reward replicas added while an
            # earlier track was running are picked up by the next one.
            fleet = fleet_mod.discover()
            reward_replicas = fleet.get(protocol.judges.reference) or []
            if not reward_replicas:
                log(f"  FAIL {track.name}: no {protocol.judges.reference} server up")
                failed += 1
                continue
            env = rollout_env(fleet, protocol, xml_reasoning=xml_reasoning)
            log(f"  reward replicas: {', '.join(f':{s.port}' for s in reward_replicas)}")
            # Any track that reaches this point is being (re)generated from
            # scratch -- complete tracks were skipped above -- so a partial
            # directory from an interrupted attempt must go, or vf-eval adds a
            # second results.jsonl and verification fails.
            out_dir = d / track.name
            if out_dir.exists():
                shutil.rmtree(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = vf_eval_cmd(
                track, model_id=model_id, base_url=base_url, key_var=key_var,
                out_dir=out_dir, protocol=protocol, mode=mode, thinking=thinking,
                n_prompts=n_prompts, max_concurrent=max_concurrent,
                sampling_args=sampling_args,
            )
            log(f"=== {track.name}: {track.env_id} {json.dumps(track.env_args)} ===")
            t0 = time.monotonic()
            with open(d / f"{track.name}.log", "ab") as logfh:
                proc = subprocess.Popen(  # noqa: S603
                    cmd, env=env, stdout=logfh, stderr=subprocess.STDOUT,
                    start_new_session=True, cwd=str(REPO),
                )
                with open(pgids, "a") as fh:
                    fh.write(f"{os.getpgid(proc.pid)} {track.name}\n")
                rc = proc.wait()
            wall = time.monotonic() - t0
            nfiles, nroll = count_rollouts(out_dir)
            status = "ok"
            reasons = []
            if rc != 0:
                reasons.append(f"vf-eval exit {rc}")
            if nfiles != 1:
                reasons.append(f"{nfiles} results.jsonl (expected 1)")
            if nroll < MIN_ROLLOUT_FRAC * expected:
                reasons.append(f"{nroll}/{expected} rollouts")
            if reasons:
                status = "failed"
                failed += 1
            manifest["tracks"][track.name] = {
                "status": status, "reasons": reasons, "rollouts": nroll,
                "wall_s": round(wall, 1), "env_id": track.env_id,
                "env_args": track.env_args, "family": track.family,
                "lineage": track.lineage,
                # Per TRACK, not per run: a complement lane runs one track at a
                # different n / offset, and the run-level keys above would
                # otherwise relabel every other track in this manifest.
                "n_prompts": n_prompts or protocol.sampling.n_prompts,
                "rollouts_per_prompt": protocol.sampling.rollouts_per_prompt,
                "row_offset": row_offset,
                "max_turns": max_turns,
                "env_overrides": env_overrides,
            }
            write_manifest(name, manifest)
            log(f"  {track.name}: {status} — {nroll} rollouts in {wall/60:.1f} min" + (f" ({'; '.join(reasons)})" if reasons else ""))
    finally:
        if vllm is not None and vllm.poll() is None:
            vllm.terminate()
            try:
                vllm.wait(30)
            except subprocess.TimeoutExpired:
                vllm.kill()
    manifest["finished"] = datetime.now().isoformat(timespec="seconds")
    write_manifest(name, manifest)
    log(f"=== generation done: {len(tracks) - failed} ok, {failed} failed ===")
    return failed


# ---------------------------------------------------------------------------
# status / stop


def status(name: str) -> str:
    d = run_dir(name)
    if not d.exists():
        return f"{d}: nothing here"
    lines = [f"run: {d}"]
    manifest = json.loads(manifest_path(name).read_text()) if manifest_path(name).is_file() else {}
    pg = d / "pgids"
    if pg.is_file():
        for line in pg.read_text().splitlines():
            pgid, _, label = line.partition(" ")
            try:
                os.killpg(int(pgid), 0)
                alive = "ALIVE"
            except (ProcessLookupError, PermissionError):
                alive = "done"
            lines.append(f"  {label:<12} pgid {pgid} {alive}")
    for track, entry in (manifest.get("tracks") or {}).items():
        lines.append(f"  {track:<12} {entry.get('status')}  rollouts={entry.get('rollouts')}")
    for tdir in sorted(p for p in d.iterdir() if p.is_dir() and p.name not in {"__pycache__"}):
        if tdir.name in (manifest.get("tracks") or {}):
            continue
        nfiles, nroll = count_rollouts(tdir)
        lines.append(f"  {tdir.name:<12} running  rollouts so far={nroll}")
    return "\n".join(lines)


def stop(name: str) -> str:
    import signal

    pg = run_dir(name) / "pgids"
    if not pg.is_file():
        return "nothing recorded"
    out = []
    entries = [line.split(" ", 1) for line in pg.read_text().splitlines() if line.strip()]
    for pgid, label in entries:
        try:
            os.killpg(int(pgid), signal.SIGTERM)
            out.append(f"stopped {label}")
        except ProcessLookupError:
            pass
    time.sleep(5)
    for pgid, _ in entries:
        try:
            os.killpg(int(pgid), signal.SIGKILL)
        except ProcessLookupError:
            pass
    pg.unlink()
    return "\n".join(out) or "nothing was running"
