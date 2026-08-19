"""RemoteMLIPEvaluator unit tests (mocked HTTP; no network, no GPU)."""

from __future__ import annotations

import asyncio
import json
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
    assert out["failure_kind"] == "invalid_structure"
    assert out["error_code"] == "invalid_structure"
    assert math.isnan(out["formation_energy"])
    assert math.isnan(out["e_above_hull"])


@pytest.mark.asyncio
async def test_score_transport_error_is_nan_invalid(monkeypatch):
    ev = _evaluator()
    ev._relax_retries = 0

    async def _post(url: str, payload: dict) -> dict:
        raise ConnectionError("server unreachable")

    monkeypatch.setattr(ev, "_post", _post)
    out = await ev.score(_na_cl())
    assert out["valid"] is False
    assert out["failure_kind"] == "infrastructure"
    assert math.isnan(out["e_above_hull"])


@pytest.mark.asyncio
async def test_indexed_score_error_is_structure_local(monkeypatch):
    ev = _evaluator()

    async def _post(url: str, payload: dict) -> dict:
        return {
            "energies_ev": [None],
            "errors": {"0": "model rejected this structure"},
        }

    monkeypatch.setattr(ev, "_post", _post)
    out = await ev.score(_na_cl())

    assert out["valid"] is False
    assert out["failure_kind"] == "structure_error"
    assert out["error_code"] == "score_failed"


@pytest.mark.asyncio
async def test_score_transport_error_retries_same_batch(monkeypatch):
    ev = _evaluator()
    calls = []

    async def _post(url: str, payload: dict) -> dict:
        calls.append(payload)
        if len(calls) == 1:
            raise ConnectionError("server restarting")
        return {"energies_ev": [-40.0], "errors": {}}

    async def _no_sleep(delay: float) -> None:
        return None

    monkeypatch.setattr(ev, "_post", _post)
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    out = await ev.score(_na_cl())

    assert out["valid"] is True
    assert calls[0] == calls[1]


@pytest.mark.asyncio
async def test_score_indexed_cuda_error_retries_same_batch(monkeypatch):
    """A poisoned worker often returns HTTP 200 with an indexed CUDA error."""
    ev = _evaluator()
    calls = []

    async def _post(url: str, payload: dict) -> dict:
        calls.append(payload)
        if len(calls) == 1:
            return {
                "backend": "equflashv2",
                "energies_ev": [None],
                "errors": {"0": "CUDA error: device-side assert triggered"},
            }
        return {
            "backend": "equflashv2",
            "energies_ev": [-40.0],
            "errors": {},
        }

    async def _no_sleep(delay: float) -> None:
        return None

    monkeypatch.setattr(ev, "_post", _post)
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    out = await ev.score(_na_cl())

    assert out["valid"] is True
    assert calls[0] == calls[1]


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
async def test_relax_score_defaults_match_the_reward_path(monkeypatch):
    ev = _evaluator()
    seen: list[dict] = []

    async def _post(url: str, payload: dict) -> dict:
        seen.append(payload)
        return {
            "energies_ev": [-40.0],
            "relaxed_cifs": list(payload["cifs"]),
            "errors": {},
        }

    monkeypatch.setattr(ev, "_post", _post)
    await ev.relax_score(_na_cl())

    # These defaults only cover ad-hoc callers; the reward path passes steps and
    # fmax explicitly from matrl.rubrics.stability. Assert they TRACK that module
    # rather than hard-coding literals, so a protocol change updates one place.
    from matrl.rubrics.stability import RELAX_FMAX, RELAX_STEPS

    assert seen[0]["steps"] == RELAX_STEPS
    assert seen[0]["fmax"] == pytest.approx(RELAX_FMAX)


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
async def test_microbatch_coalesces_concurrent_relaxes(monkeypatch):
    # Explicit batch size: this covers the coalescing MECHANISM, which is
    # independent of the deployed default (see test_relax_batch_default).
    ev = _evaluator(relax_max_batch=512)
    requests: list[dict] = []

    async def _post(url: str, payload: dict) -> dict:
        requests.append(payload)
        await asyncio.sleep(0)  # yield, like a real request would
        n = len(payload["cifs"])
        return {
            "energies_ev": [-40.0] * n,
            "relaxed_cifs": list(payload["cifs"]),
            "errors": {},
        }

    monkeypatch.setattr(ev, "_post", _post)
    a, b = await asyncio.gather(
        ev.relax_score(_na_cl(), steps=20, fmax=0.1),
        ev.relax_score(_k_br(), steps=20, fmax=0.1),
    )
    assert a["valid"] and b["valid"]
    assert len(requests) == 1
    assert len(requests[0]["cifs"]) == 2
    assert requests[0]["steps"] == 20
    assert requests[0]["fmax"] == pytest.approx(0.1)


@pytest.mark.asyncio
async def test_relax_microbatch_separates_optimizer_settings(monkeypatch):
    ev = _evaluator()
    requests: list[tuple[int, float, int]] = []

    async def _post(url: str, payload: dict) -> dict:
        n = len(payload["cifs"])
        requests.append((payload["steps"], payload["fmax"], n))
        return {
            "energies_ev": [-40.0] * n,
            "relaxed_cifs": list(payload["cifs"]),
            "errors": {},
        }

    monkeypatch.setattr(ev, "_post", _post)
    out = await asyncio.gather(
        ev.relax_score(_na_cl(), steps=10, fmax=0.1),
        ev.relax_score(_k_br(), steps=20, fmax=0.1),
    )
    assert all(r["valid"] for r in out)
    assert requests == [(10, 0.1, 1), (20, 0.1, 1)]


@pytest.mark.asyncio
async def test_relax_microbatch_respects_max_batch(monkeypatch):
    ev = _evaluator(relax_max_batch=2)
    request_sizes: list[int] = []

    async def _post(url: str, payload: dict) -> dict:
        n = len(payload["cifs"])
        request_sizes.append(n)
        return {
            "energies_ev": [-40.0] * n,
            "relaxed_cifs": list(payload["cifs"]),
            "errors": {},
        }

    monkeypatch.setattr(ev, "_post", _post)
    out = await asyncio.gather(*(
        ev.relax_score(_na_cl()) for _ in range(5)
    ))
    assert all(r["valid"] for r in out)
    assert request_sizes == [2, 2, 1]


@pytest.mark.asyncio
async def test_relaxes_arriving_during_flight_queue_for_next_batch(monkeypatch):
    ev = _evaluator(relax_max_batch=512)
    started = asyncio.Event()
    release = asyncio.Event()
    request_sizes: list[int] = []

    async def _post(url: str, payload: dict) -> dict:
        n = len(payload["cifs"])
        request_sizes.append(n)
        if len(request_sizes) == 1:
            started.set()
            await release.wait()
        return {
            "energies_ev": [-40.0] * n,
            "relaxed_cifs": list(payload["cifs"]),
            "errors": {},
        }

    monkeypatch.setattr(ev, "_post", _post)
    first = asyncio.create_task(ev.relax_score(_na_cl()))
    await started.wait()
    later = [
        asyncio.create_task(ev.relax_score(_k_br())),
        asyncio.create_task(ev.relax_score(_na_cl())),
    ]
    await asyncio.sleep(0)
    release.set()

    out = await asyncio.gather(first, *later)
    assert all(r["valid"] for r in out)
    assert request_sizes == [1, 2]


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
    monkeypatch.setenv("MATRL_MLIP_RELAX_MAX_BATCH", "12")
    ev = RemoteMLIPEvaluator(hull_cache=_FakeHull())
    assert ev._score_url == "http://env/score"
    assert ev._relax_url == "http://env/relax"
    assert ev._relax_max_batch == 12


def test_relax_batch_default_is_backend_aware(monkeypatch):
    """Autobatched models get a deep list; unknown models stay conservative."""
    monkeypatch.delenv("MATRL_MLIP_RELAX_MAX_BATCH", raising=False)
    ev = _evaluator()
    assert ev._relax_max_batch == 32
    equflash = _evaluator(expect_backend="equflashv2")
    assert equflash._relax_max_batch == 512


def test_relax_batch_default_updates_after_backend_probe(monkeypatch):
    import matrl.evaluators.remote_mlip as rm

    monkeypatch.delenv("MATRL_MLIP_RELAX_MAX_BATCH", raising=False)
    monkeypatch.setattr(rm, "probe_backend", lambda url, timeout_s=30.0: "esen")
    ev = _evaluator()
    assert ev._relax_max_batch == 32
    ev.check_backend()
    assert ev._relax_max_batch == 512


@pytest.mark.asyncio
@pytest.mark.parametrize("symbol", ["Po", "At", "Rn", "Fr", "Ra", "Mt", "Hs"])
async def test_equflash_unsupported_element_is_invalid_without_http(
    monkeypatch, symbol
):
    ev = _evaluator(expect_backend="equflashv2")
    # Production learns this from the loaded server's /health response.
    ev._supported_atomic_numbers = (
        frozenset(range(1, 84)) | frozenset(range(89, 95))
    )
    calls = []

    async def _post(url: str, payload: dict) -> dict:
        calls.append(payload)
        raise AssertionError("unsupported structure must not reach HTTP/GPU")

    monkeypatch.setattr(ev, "_post", _post)
    unsupported = Structure(Lattice.cubic(4.0), [symbol], [[0, 0, 0]])
    out = await ev.relax_score(unsupported)

    assert out["valid"] is False
    assert out["failure_kind"] == "invalid_structure"
    assert out["error_code"] == "unsupported_element"
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("symbol", ["Ac", "Th", "Pa", "U", "Np", "Pu"])
async def test_equflash_supported_actinide_reaches_http(monkeypatch, symbol):
    ev = _evaluator(expect_backend="equflashv2")
    ev._supported_atomic_numbers = (
        frozenset(range(1, 84)) | frozenset(range(89, 95))
    )
    calls = []

    async def _post(url: str, payload: dict) -> dict:
        calls.append(payload)
        return {
            "backend": "equflashv2",
            "energies_ev": [-1.0],
            "relaxed_cifs": list(payload["cifs"]),
            "errors": {},
        }

    monkeypatch.setattr(ev, "_post", _post)
    supported = Structure(Lattice.cubic(4.0), [symbol], [[0, 0, 0]])
    out = await ev.relax_score(supported)

    assert out["valid"] is True
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_retryable_backpressure_replays_same_batch(monkeypatch):
    ev = _evaluator(relax_max_batch=8)
    # Queue pressure has its own deadline and must not consume this budget.
    ev._relax_retries = 0
    calls = []

    async def _post(url: str, payload: dict) -> dict:
        calls.append(payload)
        if len(calls) <= 3:
            n = len(payload["cifs"])
            return {
                "energies_ev": [None] * n,
                "relaxed_cifs": [None] * n,
                "errors": {"__batch__": "relax queue full"},
                "error_code": "queue_full",
                "retryable": True,
            }
        n = len(payload["cifs"])
        return {
            "energies_ev": [-40.0] * n,
            "relaxed_cifs": list(payload["cifs"]),
            "errors": {},
        }

    async def _no_sleep(delay: float) -> None:
        return None

    monkeypatch.setattr(ev, "_post", _post)
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    out = await ev.relax_score(_na_cl())

    assert out["valid"] is True
    assert len(calls) == 4
    assert all(call == calls[0] for call in calls)


@pytest.mark.asyncio
async def test_indexed_cuda_relax_error_replays_same_batch(monkeypatch):
    ev = _evaluator()
    calls = []

    async def _post(url: str, payload: dict) -> dict:
        calls.append(payload)
        if len(calls) == 1:
            return {
                "backend": "equflashv2",
                "energies_ev": [None],
                "relaxed_cifs": [None],
                "errors": {"0": "CUDA error: device-side assert triggered"},
            }
        return {
            "backend": "equflashv2",
            "energies_ev": [-40.0],
            "relaxed_cifs": list(payload["cifs"]),
            "errors": {},
        }

    async def _no_sleep(delay: float) -> None:
        return None

    monkeypatch.setattr(ev, "_post", _post)
    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    out = await ev.relax_score(_na_cl())

    assert out["valid"] is True
    assert calls[0] == calls[1]


@pytest.mark.asyncio
async def test_poisoned_relax_batch_is_bisected_across_restarts(monkeypatch):
    ev = _evaluator(relax_max_batch=8)
    calls = []

    async def _post(url: str, payload: dict) -> dict:
        cifs = list(payload["cifs"])
        calls.append(cifs)
        if "bad" in cifs:
            return {
                "backend": "equflashv2",
                "energies_ev": [None] * len(cifs),
                "relaxed_cifs": [None] * len(cifs),
                "errors": {"__batch__": "CUDA device-side assert"},
                "error_code": "cuda_context_poisoned",
                "retryable": True,
            }
        return {
            "backend": "equflashv2",
            "energies_ev": [-1.0] * len(cifs),
            "relaxed_cifs": cifs,
            "errors": {},
        }

    monkeypatch.setattr(ev, "_post", _post)
    response = await ev._post_relax_with_retry(  # noqa: SLF001
        "http://fake/relax",
        {
            "cifs": ["good-a", "good-b", "bad", "good-c"],
            "steps": 500,
            "fmax": 0.02,
        },
    )

    assert response["energies_ev"] == [-1.0, -1.0, None, -1.0]
    assert response["relaxed_cifs"] == ["good-a", "good-b", None, "good-c"]
    assert response["errors"] == {"2": "CUDA device-side assert"}
    assert response["error_code"] == "cuda_structure_error"
    assert calls == [
        ["good-a", "good-b", "bad", "good-c"],
        ["good-a", "good-b"],
        ["bad", "good-c"],
        ["bad"],
        ["bad"],
        ["good-c"],
    ]


@pytest.mark.asyncio
async def test_indexed_relax_error_does_not_fail_successful_sibling(monkeypatch):
    ev = _evaluator(relax_max_batch=8)

    async def _post(url: str, payload: dict) -> dict:
        assert len(payload["cifs"]) == 2
        return {
            "energies_ev": [None, -40.0],
            "relaxed_cifs": [None, payload["cifs"][1]],
            "errors": {"0": "model rejected this structure"},
        }

    monkeypatch.setattr(ev, "_post", _post)
    failed, succeeded = await asyncio.gather(
        ev.relax_score(_na_cl()),
        ev.relax_score(_k_br()),
    )

    assert failed["valid"] is False
    assert failed["failure_kind"] == "structure_error"
    assert succeeded["valid"] is True


@pytest.mark.asyncio
async def test_cuda_oom_is_not_retried_as_poison(monkeypatch):
    ev = _evaluator()
    calls = []

    async def _post(url: str, payload: dict) -> dict:
        calls.append(payload)
        return {
            "energies_ev": [None],
            "relaxed_cifs": [None],
            "errors": {"0": "CUDA out of memory after batch isolation"},
        }

    monkeypatch.setattr(ev, "_post", _post)
    out = await ev.relax_score(_na_cl())

    assert len(calls) == 1
    assert out["failure_kind"] == "infrastructure"
    assert out["error_code"] == "resource_exhausted"


@pytest.mark.asyncio
async def test_missing_relax_url_is_infrastructure_failure():
    ev = RemoteMLIPEvaluator(
        score_url="http://fake/score", hull_cache=_FakeHull()
    )

    out = await ev.relax_score(_na_cl())

    assert out["valid"] is False
    assert out["failure_kind"] == "infrastructure"
    assert out["error_code"] == "relax_url_missing"


def test_constructor_requires_score_url(monkeypatch):
    monkeypatch.delenv("MATRL_MLIP_SCORE_URL", raising=False)
    monkeypatch.delenv("MATRL_MLIP_RELAX_URL", raising=False)
    with pytest.raises(ValueError):
        RemoteMLIPEvaluator(hull_cache=_FakeHull())


# --- backend pinning ---------------------------------------------------------


def test_health_url_derived_from_score_url():
    from matrl.evaluators.remote_mlip import health_url_for

    assert health_url_for("http://h:8300/score") == "http://h:8300/health"
    assert health_url_for("http://h:8300/relax") == "http://h:8300/health"
    assert health_url_for("http://h:8300/score/") == "http://h:8300/health"
    # Modal-style hostname endpoints have no path to strip.
    assert (
        health_url_for("https://x--esen-score.modal.run")
        == "https://x--esen-score.modal.run/health"
    )


def test_probe_backend_respects_explicit_not_ready_health(monkeypatch):
    import urllib.request

    from matrl.evaluators.remote_mlip import probe_backend

    calls = []

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return json.dumps({
                "backend": "equflashv2",
                "ready": False,
            }).encode()

    def _urlopen(request, timeout):
        calls.append(request)
        return _Response()

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen)

    with pytest.raises(RuntimeError, match="not ready"):
        probe_backend("http://fake/score")
    assert calls == ["http://fake/health"]


def test_check_backend_accepts_match(monkeypatch):
    import matrl.evaluators.remote_mlip as rm

    monkeypatch.setattr(rm, "probe_backend", lambda url, timeout_s=30.0: "equflashv2")
    advertised = frozenset(range(1, 84)) | frozenset(range(89, 95))
    monkeypatch.setattr(
        rm,
        "probe_supported_atomic_numbers",
        lambda url, timeout_s=30.0: advertised,
    )
    ev = _evaluator(expect_backend="equflashv2")
    assert ev.check_backend() == "equflashv2"
    assert ev.backend == "equflashv2"
    assert ev._supported_atomic_numbers == advertised


def test_probe_supported_atomic_numbers_reads_health(monkeypatch):
    import urllib.request

    import matrl.evaluators.remote_mlip as rm

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps({
                "backend": "equflashv2",
                "ready": True,
                "supported_atomic_numbers": [1, 8, 89, 94],
            }).encode()

    monkeypatch.setattr(
        urllib.request, "urlopen", lambda request, timeout: _Response()
    )

    assert rm.probe_supported_atomic_numbers("http://fake/score") == frozenset(
        {1, 8, 89, 94}
    )


def test_check_backend_waits_through_restart(monkeypatch):
    import matrl.evaluators.remote_mlip as rm

    outcomes = [
        RuntimeError("connection refused"),
        RuntimeError("server not ready"),
        "equflashv2",
    ]
    sleeps = []

    def _probe(url, timeout_s=30.0):
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(rm, "probe_backend", _probe)
    monkeypatch.setattr(rm.time, "sleep", sleeps.append)
    ev = _evaluator(expect_backend="equflashv2")
    ev._backend_ready_backoff_s = 0.1

    assert ev.check_backend(readiness_timeout_s=10) == "equflashv2"
    assert sleeps == [0.1, 0.1]


def test_check_backend_rejects_mismatch(monkeypatch):
    """A judge server on the reward port must fail the launch, not train."""
    import matrl.evaluators.remote_mlip as rm

    monkeypatch.setattr(rm, "probe_backend", lambda url, timeout_s=30.0: "esen")
    ev = _evaluator(expect_backend="equflashv2")
    with pytest.raises(RuntimeError, match="backend mismatch"):
        ev.check_backend()


def test_expect_backend_from_env(monkeypatch):
    monkeypatch.setenv("MATRL_MLIP_EXPECT_BACKEND", "equflashv2")
    ev = RemoteMLIPEvaluator(score_url="http://fake/score", hull_cache=_FakeHull())
    assert ev.expect_backend == "equflashv2"


@pytest.mark.asyncio
async def test_response_backend_mismatch_fails_closed(monkeypatch, caplog):
    """A server replaced mid-run must not contribute another model's energy."""
    ev = _evaluator(expect_backend="equflashv2")

    async def _post(url: str, payload: dict) -> dict:
        return {"backend": "esen", "energies_ev": [-40.0], "errors": {},
                "wall_s": 0.5}

    monkeypatch.setattr(ev, "_post", _post)
    with caplog.at_level("ERROR"):
        out = await ev.score(_na_cl())
    assert out["valid"] is False
    assert out["failure_kind"] == "infrastructure"
    assert out["error_code"] == "score_failed"
    assert ev.backend is None
    assert any(
        "backend mismatch" in r.getMessage().lower() for r in caplog.records
    )


# --- timing accounting -------------------------------------------------------


@pytest.mark.asyncio
async def test_timing_stats_accumulate(monkeypatch):
    ev = _evaluator()

    async def _post(url: str, payload: dict) -> dict:
        n = len(payload["cifs"])
        return {"backend": "equflashv2", "energies_ev": [-40.0] * n,
                "errors": {}, "wall_s": 0.25 * n}

    monkeypatch.setattr(ev, "_post", _post)
    await asyncio.gather(ev.score(_na_cl()), ev.score(_k_br()))
    stats = ev.timing_stats()
    assert stats["backend"] == "equflashv2"
    score = stats["endpoints"]["score"]
    assert score["structures"] == 2
    assert score["failed_requests"] == 0
    # Server-reported compute is tracked separately from elapsed wall time.
    assert stats["total_server_s"] == pytest.approx(0.5)
    assert score["server_s_per_structure"] == pytest.approx(0.25)
    assert score["wall_span_s"] >= 0
    assert score["structures_per_s"] is None or score["structures_per_s"] > 0


@pytest.mark.asyncio
async def test_timing_counts_failed_requests(monkeypatch):
    ev = _evaluator()
    ev._relax_retries = 0

    async def _post(url: str, payload: dict) -> dict:
        raise RuntimeError("connection refused")

    monkeypatch.setattr(ev, "_post", _post)
    out = await ev.score(_na_cl())
    assert out["valid"] is False
    score = ev.timing_stats()["endpoints"]["score"]
    assert score["requests"] == 1 and score["failed_requests"] == 1
    assert score["server_s"] == 0.0


@pytest.mark.asyncio
async def test_relax_records_timing(monkeypatch):
    ev = _evaluator()
    s = _na_cl()

    async def _post(url: str, payload: dict) -> dict:
        return {"backend": "orb-mpa", "energies_ev": [-40.0],
                "relaxed_cifs": [s.to(fmt="cif")], "errors": {}, "wall_s": 3.0}

    monkeypatch.setattr(ev, "_post", _post)
    await ev.relax_score(s, steps=20, fmax=0.1)
    relax = ev.timing_stats()["endpoints"]["relax"]
    assert relax["requests"] == 1 and relax["structures"] == 1
    assert relax["server_s"] == pytest.approx(3.0)


@pytest.mark.asyncio
async def test_concurrent_relaxes_record_one_batched_request(monkeypatch):
    """Concurrent relax calls become one timed HTTP request."""
    # Explicit batch size — mechanism test, not the deployed default.
    ev = _evaluator(relax_max_batch=512)
    s = _na_cl()
    cif = s.to(fmt="cif")

    async def _post(url: str, payload: dict) -> dict:
        await asyncio.sleep(0.2)
        n = len(payload["cifs"])
        return {"backend": "esen", "energies_ev": [-40.0] * n,
                "relaxed_cifs": [cif] * n, "errors": {}, "wall_s": 0.2}

    monkeypatch.setattr(ev, "_post", _post)
    n = 5
    await asyncio.gather(*(ev.relax_score(s) for _ in range(n)))
    relax = ev.timing_stats()["endpoints"]["relax"]
    assert relax["requests"] == 1
    assert relax["structures"] == n
    assert relax["wall_span_s"] < 0.2 * n
    assert relax["mean_concurrency"] == pytest.approx(1.0)
    assert relax["structures_per_s"] > n / (0.2 * n)


# --- shared reward-engine factory (ST/MT matched-pair guarantee) -------------


def test_build_reward_engine_expect_without_url_raises(monkeypatch):
    """EXPECT_BACKEND without a URL must fail, not silently use CHGNet —
    that silent fallback is how a matched pair trains on different rewards."""
    from matrl.evaluators.remote_mlip import build_reward_engine

    monkeypatch.delenv("MATRL_MLIP_SCORE_URL", raising=False)
    monkeypatch.setenv("MATRL_MLIP_EXPECT_BACKEND", "equflashv2")
    with pytest.raises(RuntimeError, match="refusing to silently fall back"):
        build_reward_engine()


def test_build_reward_engine_remote_when_url_set(monkeypatch):
    import matrl.evaluators.remote_mlip as rm

    from types import SimpleNamespace

    monkeypatch.setenv("MATRL_MLIP_SCORE_URL", "http://fake/score")
    monkeypatch.delenv("MATRL_MLIP_EXPECT_BACKEND", raising=False)
    sentinel = SimpleNamespace(backend="equflashv2")
    monkeypatch.setattr(rm, "build_remote_mlip", lambda: sentinel)
    assert rm.build_reward_engine() is sentinel


def test_both_envs_share_the_reward_engine_factory():
    """The two training envs must select their reward engine through the ONE
    shared code path — no per-env drift."""
    import ast
    from pathlib import Path

    for env in ("stability_single_turn", "stability_multi_turn"):
        src = Path(f"matrl/envs/{env}.py").read_text()
        assert "build_reward_engine()" in src, env
        # No env-local selection logic left behind.
        assert "MATRL_MLIP_SCORE_URL" not in src, env
        assert "build_chgnet" not in src, env
        ast.parse(src)


@pytest.mark.asyncio
async def test_relax_keeps_many_requests_in_flight_for_server_batching(monkeypatch):
    """The client must offer concurrency so the server dispatcher can batch.

    The server's _RelaxDispatcher coalesces whatever is in flight into one
    TorchSim work list. A client that keeps a single request outstanding gives
    it nothing to coalesce, so every "batch" is a batch of one. Measured
    2026-08-07 on equflashv2/A100 through this evaluator, 128 heterogeneous
    cells: 1 in flight -> 21.4 structures/min, 32 in flight -> 244.6/min.

    This pins the in-flight behaviour rather than the throughput: if someone
    restores the old one-at-a-time drain queue, RL silently loses ~11x.
    """
    ev = _evaluator(relax_max_batch=1)
    concurrent = 0
    peak = 0

    async def _post(url: str, payload: dict) -> dict:
        nonlocal concurrent, peak
        concurrent += 1
        peak = max(peak, concurrent)
        await asyncio.sleep(0.01)  # hold it open so overlap is observable
        concurrent -= 1
        n = len(payload["cifs"])
        return {
            "energies_ev": [-40.0] * n,
            "relaxed_cifs": list(payload["cifs"]),
            "errors": {},
        }

    monkeypatch.setattr(ev, "_post", _post)
    out = await asyncio.gather(*(ev.relax_score(_na_cl()) for _ in range(16)))
    assert all(r["valid"] for r in out)
    assert peak > 1, (
        "relax requests were serialized — the server dispatcher cannot batch "
        "what is not in flight (see MATRL_MLIP_RELAX_INFLIGHT)"
    )


@pytest.mark.asyncio
async def test_relax_inflight_is_configurable(monkeypatch):
    """MATRL_MLIP_RELAX_INFLIGHT=1 restores serialized relax.

    Needed against a server WITHOUT the dispatcher, where concurrent requests
    thrash one GPU instead of batching (the original ~18x penalty).
    """
    monkeypatch.setenv("MATRL_MLIP_RELAX_INFLIGHT", "1")
    ev = _evaluator(relax_max_batch=1)
    concurrent = 0
    peak = 0

    async def _post(url: str, payload: dict) -> dict:
        nonlocal concurrent, peak
        concurrent += 1
        peak = max(peak, concurrent)
        await asyncio.sleep(0.01)
        concurrent -= 1
        n = len(payload["cifs"])
        return {"energies_ev": [-40.0] * n, "relaxed_cifs": list(payload["cifs"]), "errors": {}}

    monkeypatch.setattr(ev, "_post", _post)
    await asyncio.gather(*(ev.relax_score(_na_cl()) for _ in range(8)))
    assert peak == 1, f"expected serialized relax with INFLIGHT=1, saw {peak} concurrent"


@pytest.mark.asyncio
async def test_dead_flushers_are_replaced_per_replica(monkeypatch):
    monkeypatch.setenv("MATRL_MLIP_RELAX_INFLIGHT", "2")
    ev = RemoteMLIPEvaluator(
        score_url="http://fake/score",
        relax_url="http://a/relax,http://b/relax",
        hull_cache=_FakeHull(),
    )
    hold = asyncio.Event()

    async def _hold_flusher(url: str) -> None:
        await hold.wait()

    monkeypatch.setattr(ev, "_flush_relax_loop", _hold_flusher)
    ev._ensure_relax_flusher()  # noqa: SLF001
    original_b = {
        task
        for task, url in ev._relax_flush_tasks.items()  # noqa: SLF001
        if url == "http://b/relax"
    }
    dead_a = [
        task
        for task, url in ev._relax_flush_tasks.items()  # noqa: SLF001
        if url == "http://a/relax"
    ]
    for task in dead_a:
        task.cancel()
    await asyncio.gather(*dead_a, return_exceptions=True)

    ev._ensure_relax_flusher()  # noqa: SLF001
    counts = {
        url: sum(
            task_url == url and not task.done()
            for task, task_url in ev._relax_flush_tasks.items()  # noqa: SLF001
        )
        for url in ("http://a/relax", "http://b/relax")
    }
    current_b = {
        task
        for task, url in ev._relax_flush_tasks.items()  # noqa: SLF001
        if url == "http://b/relax"
    }

    assert counts == {"http://a/relax": 2, "http://b/relax": 2}
    assert current_b == original_b
    for task in ev._relax_flush_tasks:  # noqa: SLF001
        task.cancel()
    await asyncio.gather(*ev._relax_flush_tasks, return_exceptions=True)  # noqa: SLF001


@pytest.mark.asyncio
async def test_total_energies_returns_raw_energies_in_order(monkeypatch):
    """The elastic (bulk-modulus) workflow needs the potential's own energies.

    Same batched /score transport as `score`, no hull lookup, index-aligned.
    """
    ev = _evaluator()
    structures = [_na_cl(), _k_br(), _na_cl()]

    async def _post(url: str, payload: dict) -> dict:
        assert url == "http://fake/score"
        # One batch for the whole strain set, not one request per cell.
        assert len(payload["cifs"]) == 3
        return {"energies_ev": [-40.0, -41.5, -42.0], "errors": {}}

    monkeypatch.setattr(ev, "_post", _post)
    assert await ev.total_energies(structures) == [-40.0, -41.5, -42.0]


@pytest.mark.asyncio
async def test_total_energies_marks_failures_as_none(monkeypatch):
    """A hole must stay visible: a partial strain set would bias the fit."""
    ev = _evaluator()

    async def _post(url: str, payload: dict) -> dict:
        return {
            "energies_ev": [-40.0, None],
            "errors": {"1": "structure rejected by backend"},
        }

    monkeypatch.setattr(ev, "_post", _post)
    out = await ev.total_energies([_na_cl(), _k_br()])
    assert out[0] == -40.0 and out[1] is None


@pytest.mark.asyncio
async def test_total_energies_skips_pathological_cells_without_a_request(monkeypatch):
    ev = _evaluator()
    tiny = Structure(Lattice.cubic(0.5), ["Na", "Cl"], [[0, 0, 0], [0.5, 0, 0]])
    calls = []

    async def _post(url: str, payload: dict) -> dict:
        calls.append(payload)
        return {"energies_ev": [-40.0], "errors": {}}

    monkeypatch.setattr(ev, "_post", _post)
    out = await ev.total_energies([tiny, _na_cl()])
    assert out[0] is None and out[1] == -40.0
    assert len(calls) == 1 and len(calls[0]["cifs"]) == 1
