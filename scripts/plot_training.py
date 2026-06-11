"""Generate training-curve plots from prime-rl run logs.

Parses orchestrator logs (reward, turns) and trainer torchrun stdout (loss,
entropy, mismatch KL) for the SFT and RL runs, writes PNGs to
report-results/plots/.

Logs may contain several attempts in one file (crashed runs share the
output_dir): we keep the last monotonically-increasing step sequence.
"""

from __future__ import annotations

import glob
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "report-results" / "plots"
OUT.mkdir(parents=True, exist_ok=True)

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _last_run(pairs: list[tuple[int, dict]]) -> list[tuple[int, dict]]:
    """Keep only the final attempt: split where the step counter resets."""
    runs, cur = [], []
    prev = -1
    for step, vals in pairs:
        if step <= prev and cur:
            runs.append(cur)
            cur = []
        cur.append((step, vals))
        prev = step
    if cur:
        runs.append(cur)
    return runs[-1] if runs else []


def parse_orchestrator(path: str) -> list[tuple[int, dict]]:
    pat = re.compile(
        r"SUCCESS Step (\d+) \|[^|]*\| Reward ([\d.-]+) \| Trainable (\d+)/(\d+)"
        r"[^|]*\| Turns ([\d.]+)"
    )
    out = []
    for line in open(path, errors="ignore"):
        m = pat.search(ANSI.sub("", line))
        if m:
            out.append(
                (
                    int(m.group(1)),
                    {
                        "reward": float(m.group(2)),
                        "trainable": int(m.group(3)) / int(m.group(4)),
                        "turns": float(m.group(5)),
                    },
                )
            )
    return _last_run(out)


def parse_trainer(run_dir: str) -> list[tuple[int, dict]]:
    pat = re.compile(
        r"SUCCESS Step (\d+) \|[^|]*\| Loss ([\d.-]+)(?: \| Entropy ([\d.]+)"
        r" \| Mismatch KL ([\d.]+))?"
    )
    out = []
    for f in sorted(glob.glob(f"{run_dir}/logs/trainer/torchrun/*/attempt_0/0/stdout.log")):
        for line in open(f, errors="ignore"):
            m = pat.search(ANSI.sub("", line))
            if m:
                vals = {"loss": float(m.group(2))}
                if m.group(3):
                    vals["entropy"] = float(m.group(3))
                    vals["kl"] = float(m.group(4))
                out.append((int(m.group(1)), vals))
    return _last_run(out)


def smooth(ys: list[float], k: int = 5) -> list[float]:
    return [sum(ys[max(0, i - k + 1) : i + 1]) / len(ys[max(0, i - k + 1) : i + 1]) for i in range(len(ys))]


def series(pairs, key, offset=0):
    xs = [s + offset for s, v in pairs if key in v]
    ys = [v[key] for _, v in pairs if key in v]
    return xs, ys


# ---- load ----------------------------------------------------------------
st = parse_orchestrator(ROOT / "runs/rl/qwen35_st_v4/logs/orchestrator.log")
mt1 = parse_orchestrator(ROOT / "runs/rl/qwen35_mt_v4/logs/orchestrator.log")
mt2 = parse_orchestrator(ROOT / "runs/rl/qwen35_mt_v4_ext/logs/orchestrator.log")
st_tr = parse_trainer(str(ROOT / "runs/rl/qwen35_st_v4"))
mt1_tr = parse_trainer(str(ROOT / "runs/rl/qwen35_mt_v4"))
mt2_tr = parse_trainer(str(ROOT / "runs/rl/qwen35_mt_v4_ext"))
sft_tr = parse_trainer(str(ROOT / "runs/sft/qwen35_v2"))

# ---- 1. RL train reward --------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5))
x, y = series(st, "reward")
ax.plot(x, smooth(y), label="single-turn RL", color="tab:blue")
ax.plot(x, y, color="tab:blue", alpha=0.2)
x1, y1 = series(mt1, "reward")
x2, y2 = series(mt2, "reward", offset=100)
ax.plot(x1 + x2, smooth(y1 + y2), label="multi-turn RL", color="tab:red")
ax.plot(x1 + x2, y1 + y2, color="tab:red", alpha=0.2)
ax.axvline(100, color="gray", ls=":", lw=1)
ax.text(101, ax.get_ylim()[0] + 0.05, "mt extension resume", fontsize=8, color="gray")
ax.set_xlabel("RL step")
ax.set_ylabel("train reward (rubric v4)")
ax.set_title("GRPO train reward — Qwen3.5-4B (SFT init)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "rl_train_reward.png", dpi=150)

# ---- 2. MT turns per episode ----------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4))
x1, y1 = series(mt1, "turns")
x2, y2 = series(mt2, "turns", offset=100)
ax.plot(x1 + x2, smooth(y1 + y2), color="tab:red", label="multi-turn agent")
ax.plot(x1 + x2, y1 + y2, color="tab:red", alpha=0.2)
ax.axhline(1.0, color="tab:blue", ls="--", lw=1, label="single-turn (1 by construction)")
ax.axvline(100, color="gray", ls=":", lw=1)
ax.set_xlabel("RL step")
ax.set_ylabel("turns per episode (max 8)")
ax.set_title("Tool-loop length during RL")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "rl_mt_turns.png", dpi=150)

# ---- 2b. Combined overview (both methods on every comparable axis) ---------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
panels = [
    ("reward", "train reward (rubric v4)", axes[0][0]),
    ("trainable", "trainable rollout fraction", axes[0][1]),
]
for key, title, ax in panels:
    x, y = series(st, key)
    ax.plot(x, smooth(y), label="single-turn", color="tab:blue")
    x1, y1 = series(mt1, key)
    x2, y2 = series(mt2, key, offset=100)
    ax.plot(x1 + x2, smooth(y1 + y2), label="multi-turn", color="tab:red")
    ax.set_title(title)
    ax.set_xlabel("RL step")
    ax.grid(alpha=0.3)
    ax.legend()
for key, title, ax in [("entropy", "policy entropy", axes[1][0]), ("kl", "mismatch KL", axes[1][1])]:
    x, y = series(st_tr, key)
    ax.plot(x, smooth(y), label="single-turn", color="tab:blue")
    x1, y1 = series(mt1_tr, key)
    x2, y2 = series(mt2_tr, key, offset=100)
    ax.plot(x1 + x2, smooth(y1 + y2), label="multi-turn", color="tab:red")
    ax.set_title(title)
    ax.set_xlabel("RL step")
    ax.grid(alpha=0.3)
    ax.legend()
fig.suptitle("RL training overview — single-turn vs multi-turn (Qwen3.5-4B, rubric v4)")
fig.tight_layout()
fig.savefig(OUT / "rl_overview.png", dpi=150)

# ---- 3. Trainer entropy + mismatch KL -------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for pairs, label, color, off in [
    (st_tr, "single-turn", "tab:blue", 0),
    (mt1_tr, "multi-turn", "tab:red", 0),
    (mt2_tr, None, "tab:red", 100),
]:
    x, y = series(pairs, "entropy", offset=off)
    axes[0].plot(x, smooth(y), label=label, color=color)
    x, y = series(pairs, "kl", offset=off)
    axes[1].plot(x, smooth(y), label=label, color=color)
axes[0].set_title("policy entropy")
axes[1].set_title("vLLM/trainer mismatch KL")
for a in axes:
    a.set_xlabel("RL step")
    a.grid(alpha=0.3)
axes[0].legend()
fig.tight_layout()
fig.savefig(OUT / "rl_entropy_kl.png", dpi=150)

# ---- 4. SFT loss -----------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 4))
x, y = series(sft_tr, "loss")
ax.plot(x, y, color="tab:green", alpha=0.3)
ax.plot(x, smooth(y), color="tab:green")
ax.set_xlabel("SFT step")
ax.set_ylabel("loss")
ax.set_title("Cold-start SFT — Qwen3.5-4B on matrl-sft-v2 (735 traces)")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "sft_loss.png", dpi=150)

print("wrote:", sorted(p.name for p in OUT.glob("*.png")))
