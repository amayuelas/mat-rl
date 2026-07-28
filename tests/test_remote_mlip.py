"""RemoteMLIPEvaluator unit tests (mocked HTTP; no network, no GPU)."""

from __future__ import annotations

import asyncio
import math
from typing import Any

import pytest
from pymatgen.core import Lattice, Structure

from matrl.evaluators.remote_mlip import RemoteMLIPEvaluator


def _na_cl() -> Structure:
    return Structure.from_spacegroup(
        225, Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0, 0]]
    )


def _k_br() -> Structure:
    return Structure.from_spacegroup(
        225, Lattice.cubic(6.6), ["K", "Br"], [[0, 0, 0], [0.5, 0, 0]]
    )


class _FakeHull:
    """Deterministic stand-in for MPConvexHullCache."""

    def formation_energy_per_atom(self, structure: Any, e_tot: float) -> float:
        return e_tot / len(structure) + 4.0

    def e_above_hull(self, structure: Any, e_tot: float) -> float:
        return 0.05


def _evaluator(**kw) -> RemoteMLIPEvaluator:
    return RemoteMLIPEvaluator(
        score_url="http://fake/score",
        relax_url="http://fake/relax",
        hull_cache=_FakeHull(),
        **kw,
    )


@pytest.mark.asyncio
async def test_score_hull_derived_keys(monkeypatch):
    ev = _evaluator()
    s = _na_cl()

    async def _post(url: str, payload: dict) -> dict:
        assert url == "http://fake/score"
        assert isinstance(payload["cifs"], list) and len(payload["cifs"]) == 1
        # Round-trippable CIF made it over the wire.
        Structure.from_str(payload["cifs"][0], fmt="cif")
        return {"energies_ev": [-40.0], "errors": {}}

    monkeypatch.setattr(ev, "_post", _post)
    out = await ev.score(s)
    assert out["valid"] is True
    assert out["formation_energy"] == pytest.approx(-40.0 / len(s) + 4.0)
    assert out["e_above_hull"] == pytest.approx(0.05)


@pytest.mark.asyncio
async def test_score_null_energy_is_nan_invalid(monkeypatch):
    ev = _evaluator()

    async def _post(url: str, payload: dict) -> dict:
        return {"energies_ev": [None], "errors": {"0": "prescreen failed"}}

    monkeypatch.setattr(ev, "_post", _post)
    out = await ev.score(_na_cl())
    assert out["valid"] is False
    assert math.isnan(out["formation_energy"])
    assert math.isnan(out["e_above_hull"])


@pytest.mark.asyncio
async def test_score_transport_error_is_nan_invalid(monkeypatch):
    ev = _evaluator()

    async def _post(url: str, payload: dict) -> dict:
        raise ConnectionError("server unreachable")

    monkeypatch.setattr(ev, "_post", _post)
    out = await ev.score(_na_cl())
    assert out["valid"] is False
    assert math.isnan(out["e_above_hull"])


@pytest.mark.asyncio
async def test_score_pathological_cell_skips_http(monkeypatch):
    ev = _evaluator()
    calls: list[dict] = []

    async def _post(url: str, payload: dict) -> dict:
        calls.append(payload)
        return {"energies_ev": [], "errors": {}}

    monkeypatch.setattr(ev, "_post", _post)
    # 1000 A lattice: pathological (volume/atom and abc guards).
    bad = Structure(Lattice.cubic(1000.0), ["Na"], [[0, 0, 0]])
    out = await ev.score(bad)
    assert out["valid"] is False
    assert calls == []


@pytest.mark.asyncio
async def test_relax_score_roundtrips_relaxed_cif(monkeypatch):
    ev = _evaluator()
    relaxed_in = _k_br()
    seen: list[dict] = []

    async def _post(url: str, payload: dict) -> dict:
        assert url == "http://fake/relax"
        seen.append(payload)
        return {
            "energies_ev": [-20.0],
            "relaxed_cifs": [relaxed_in.to(fmt="cif")],
            "errors": {},
        }

    monkeypatch.setattr(ev, "_post", _post)
    out = await ev.relax_score(_na_cl(), steps=7, fmax=0.25)
    assert seen[0]["steps"] == 7
    assert seen[0]["fmax"] == 0.25
    assert out["valid"] is True
    assert out["formation_energy"] == pytest.approx(-20.0 / len(relaxed_in) + 4.0)
    rs = out["relaxed_structure"]
    assert isinstance(rs, Structure)
    assert rs.composition.reduced_formula == "KBr"


@pytest.mark.asyncio
async def test_relax_score_null_energy_keeps_input_structure(monkeypatch):
    ev = _evaluator()
    s = _na_cl()

    async def _post(url: str, payload: dict) -> dict:
        return {"energies_ev": [None], "relaxed_cifs": [None], "errors": {"0": "boom"}}

    monkeypatch.setattr(ev, "_post", _post)
    out = await ev.relax_score(s)
    assert out["valid"] is False
    assert math.isnan(out["formation_energy"])
    assert out["relaxed_structure"] is s


@pytest.mark.asyncio
async def test_microbatch_coalesces_concurrent_scores(monkeypatch):
    ev = _evaluator()
    requests: list[list[str]] = []

    async def _post(url: str, payload: dict) -> dict:
        requests.append(payload["cifs"])
        await asyncio.sleep(0)  # yield, like a real request would
        return {"energies_ev": [-40.0] * len(payload["cifs"]), "errors": {}}

    monkeypatch.setattr(ev, "_post", _post)
    a, b = await asyncio.gather(ev.score(_na_cl()), ev.score(_k_br()))
    assert a["valid"] and b["valid"]
    # Both concurrent calls rode a single HTTP request.
    assert len(requests) == 1
    assert len(requests[0]) == 2


@pytest.mark.asyncio
async def test_microbatch_queued_during_flight_goes_next_batch(monkeypatch):
    ev = _evaluator()
    requests: list[int] = []
    in_flight = asyncio.Event()
    release = asyncio.Event()

    async def _post(url: str, payload: dict) -> dict:
        requests.append(len(payload["cifs"]))
        if len(requests) == 1:
            in_flight.set()
            await release.wait()
        return {"energies_ev": [-40.0] * len(payload["cifs"]), "errors": {}}

    monkeypatch.setattr(ev, "_post", _post)
    t1 = asyncio.create_task(ev.score(_na_cl()))
    await in_flight.wait()  # first request is on the wire
    t2 = asyncio.create_task(ev.score(_k_br()))
    await asyncio.sleep(0)  # let t2 enqueue while request 1 is in flight
    release.set()
    r1, r2 = await asyncio.gather(t1, t2)
    assert r1["valid"] and r2["valid"]
    # Second call was flushed as its own batch after the first returned.
    assert requests == [1, 1]


def test_constructor_reads_env(monkeypatch):
    monkeypatch.setenv("MATRL_MLIP_SCORE_URL", "http://env/score")
    monkeypatch.setenv("MATRL_MLIP_RELAX_URL", "http://env/relax")
    ev = RemoteMLIPEvaluator(hull_cache=_FakeHull())
    assert ev._score_url == "http://env/score"
    assert ev._relax_url == "http://env/relax"


def test_constructor_requires_score_url(monkeypatch):
    monkeypatch.delenv("MATRL_MLIP_SCORE_URL", raising=False)
    monkeypatch.delenv("MATRL_MLIP_RELAX_URL", raising=False)
    with pytest.raises(ValueError):
        RemoteMLIPEvaluator(hull_cache=_FakeHull())
