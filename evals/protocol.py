"""Load evals/protocol.toml into a typed object and stamp it into results.

The protocol is data, not code: the same file is read by generate (sampling,
track conditions), judge (relax, thresholds, judges, base rates) and report
(which protocol a result belongs to). ``Protocol.stamp()`` is what gets
written next to every result so a table can never silently mix protocols.
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EVALS_DIR = Path(__file__).resolve().parent
REPO = EVALS_DIR.parent
DEFAULT_PROTOCOL_PATH = EVALS_DIR / "protocol.toml"


@dataclass(frozen=True)
class Relax:
    steps: int
    fmax: float
    optimizer: str


@dataclass(frozen=True)
class Stability:
    stable: float
    metastable: float


@dataclass(frozen=True)
class Judges:
    reference: str
    heldout: tuple[str, ...]
    optional: tuple[str, ...]

    @property
    def all(self) -> tuple[str, ...]:
        return (self.reference, *self.heldout, *self.optional)


@dataclass(frozen=True)
class Sampling:
    n_prompts: int
    rollouts_per_prompt: int
    max_tokens: int
    max_tokens_api: int
    max_concurrency_api: int

    @property
    def rollouts_per_track(self) -> int:
        return self.n_prompts * self.rollouts_per_prompt


@dataclass(frozen=True)
class MultiTurn:
    max_turns: int
    max_evaluations: int


@dataclass(frozen=True)
class Protocol:
    name: str
    judges: Judges
    relax: Relax
    stability: Stability
    sampling: Sampling
    multi_turn: MultiTurn
    tracks: dict[str, dict[str, Any]]
    property: dict[str, Any]
    raw: dict[str, Any] = field(repr=False)
    path: Path = field(repr=False)

    # -- stamping -----------------------------------------------------------

    @property
    def digest(self) -> str:
        """Content hash of the TOML, so two results are comparable iff equal."""
        return hashlib.sha256(
            json.dumps(self.raw, sort_keys=True).encode()
        ).hexdigest()[:12]

    def stamp(self) -> dict[str, Any]:
        """What gets written to results/<model>/protocol.json."""
        return {"name": self.name, "digest": self.digest, "protocol": self.raw}

    # -- convenience --------------------------------------------------------

    def band_gap_condition(self) -> str:
        return str(self.tracks.get("bandgap", {}).get("condition", "ladder"))

    def bulk_condition(self) -> str | float:
        value = self.tracks.get("bulk", {}).get("condition", "ladder")
        return value if isinstance(value, str) else float(value)

    def base_rate(self, prop: str, key: str) -> float | None:
        table = self.property.get("base_rates", {}).get(prop, {})
        value = table.get(key)
        return None if value is None else float(value)


def load_protocol(path: str | Path | None = None) -> Protocol:
    p = Path(path) if path else DEFAULT_PROTOCOL_PATH
    raw = tomllib.loads(p.read_text())
    judges = raw["judges"]
    relax = raw["relax"]
    stability = raw["stability"]
    sampling = raw["sampling"]
    mt = raw["multi_turn"]
    return Protocol(
        name=str(raw["protocol"]["name"]),
        judges=Judges(
            reference=str(judges["reference"]),
            heldout=tuple(judges.get("heldout", [])),
            optional=tuple(judges.get("optional", [])),
        ),
        relax=Relax(
            steps=int(relax["steps"]),
            fmax=float(relax["fmax"]),
            optimizer=str(relax.get("optimizer", "")),
        ),
        stability=Stability(
            stable=float(stability["stable_ev_per_atom"]),
            metastable=float(stability["metastable_ev_per_atom"]),
        ),
        sampling=Sampling(
            n_prompts=int(sampling["n_prompts"]),
            rollouts_per_prompt=int(sampling["rollouts_per_prompt"]),
            max_tokens=int(sampling["max_tokens"]),
            max_tokens_api=int(sampling["max_tokens_api"]),
            max_concurrency_api=int(sampling["max_concurrency_api"]),
        ),
        multi_turn=MultiTurn(
            max_turns=int(mt["max_turns"]),
            max_evaluations=int(mt["max_evaluations"]),
        ),
        tracks=dict(raw.get("tracks", {})),
        property=dict(raw.get("property", {})),
        raw=raw,
        path=p,
    )


def read_stamp(model_dir: Path) -> dict[str, Any] | None:
    """The protocol a results directory was produced under, or None (legacy)."""
    f = model_dir / "protocol.json"
    if not f.is_file():
        return None
    try:
        return json.loads(f.read_text())
    except (OSError, json.JSONDecodeError):
        return None
