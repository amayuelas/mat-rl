"""RemoteBandGapEvaluator unit tests (mocked HTTP; no server, no GPU).

The point of the remote path is that a training env with mace-torch — which
pins e3nn 0.4.4 and so can never hold MatterSim — still gets band gaps. These
tests run in exactly that env, which is why they mock the transport.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from pymatgen.core import Lattice, Structure

from matrl.evaluators.remote_band_gap import (
    RemoteBandGapEvaluator,
    build_band_gap_evaluator,
    health_url_for,
)


def _si() -> Structure:
    return Structure.from_spacegroup("Fd-3m", Lattice.cubic(5.43), ["Si"], [[0, 0, 0]])


def _na_cl() -> Structure:
    return Structure.from_spacegroup(
        225, Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0, 0]]
    )


def _evaluator(**kw) -> RemoteBandGapEvaluator:
    return RemoteBandGapEvaluator("http://fake/band_gap", **kw)


@pytest.mark.asyncio
async def test_score_returns_the_served_value(monkeypatch):
    ev = _evaluator()

    async def _post(url: str, payload: dict) -> dict:
        assert url == "http://fake/band_gap"
        # Round-trippable CIF made it over the wire.
        Structure.from_str(payload["cifs"][0], fmt="cif")
        return {"backend": "bandgap-mattersim", "band_gaps_ev": [1.23], "errors": {}}

    monkeypatch.setattr(ev, "_post", _post)
    assert await ev.score(_si()) == {"band_gap_ev": 1.23}
    assert ev.backend == "bandgap-mattersim"


@pytest.mark.asyncio
async def test_concurrent_calls_batch_and_stay_index_aligned(monkeypatch):
    """Rollouts call this concurrently; a misaligned batch would hand one
    rollout another's number, which no downstream check could catch."""
    ev = _evaluator()
    batches: list[int] = []

    async def _post(url: str, payload: dict) -> dict:
        batches.append(len(payload["cifs"]))
        gaps = [
            5.0 if "Na" in cif else 0.5 for cif in payload["cifs"]
        ]
        return {"band_gaps_ev": gaps, "errors": {}}

    monkeypatch.setattr(ev, "_post", _post)
    out = await asyncio.gather(
        ev.score(_na_cl()), ev.score(_si()), ev.score(_na_cl()), ev.score(_si())
    )

    assert [o["band_gap_ev"] for o in out] == [5.0, 0.5, 5.0, 0.5]
    assert batches == [4]  # one request, not four


@pytest.mark.asyncio
async def test_per_structure_error_raises_only_for_that_caller(monkeypatch):
    ev = _evaluator()

    async def _post(url: str, payload: dict) -> dict:
        return {
            "band_gaps_ev": [None, 0.5],
            "errors": {"0": "ValueError: could not convert structure"},
        }

    monkeypatch.setattr(ev, "_post", _post)
    bad, good = await asyncio.gather(
        ev.score(_na_cl()), ev.score(_si()), return_exceptions=True
    )

    assert isinstance(bad, RuntimeError) and "could not convert" in str(bad)
    assert good == {"band_gap_ev": 0.5}


@pytest.mark.asyncio
async def test_transport_failure_raises_for_every_caller(monkeypatch):
    """The tool layer turns this into an error dict and refunds the call."""
    ev = _evaluator()

    async def _post(url: str, payload: dict) -> dict:
        raise ConnectionError("connection refused")

    monkeypatch.setattr(ev, "_post", _post)
    results = await asyncio.gather(
        ev.score(_si()), ev.score(_na_cl()), return_exceptions=True
    )
    assert all(isinstance(r, RuntimeError) for r in results)
    assert all("connection refused" in str(r) for r in results)


def test_health_url_derivation():
    assert health_url_for("http://h:8306/band_gap") == "http://h:8306/health"
    assert health_url_for("http://h:8306/band_gap/") == "http://h:8306/health"
    assert health_url_for("http://h:8306") == "http://h:8306/health"


def test_requires_a_url(monkeypatch):
    monkeypatch.delenv("MATRL_BAND_GAP_URL", raising=False)
    with pytest.raises(ValueError, match="MATRL_BAND_GAP_URL"):
        RemoteBandGapEvaluator()


def test_factory_prefers_the_server(monkeypatch):
    """`MATRL_BAND_GAP_URL` set -> no MatterSim import is attempted."""
    monkeypatch.setenv("MATRL_BAND_GAP_URL", "http://fake/band_gap")
    probed: list[str] = []
    monkeypatch.setattr(
        RemoteBandGapEvaluator,
        "check_server",
        lambda self, timeout_s=30.0: probed.append(self._url) or "bandgap-mattersim",
    )

    evaluator: Any = build_band_gap_evaluator()

    assert isinstance(evaluator, RemoteBandGapEvaluator)
    assert probed == ["http://fake/band_gap"]
