"""Timing/compute accounting in the MLIP service core + judge-panel helpers.

No GPU, no network: the backends are stubbed, so what is under test is the
plumbing that reports what a backend costs (scripts/mlip_service_core.py) and
the multi-judge wiring in scripts/sun_from_eval.py.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _load(name: str):
    """Import a scripts/*.py module (scripts/ is not a package)."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


core = _load("mlip_service_core")


class _StubBackend(core.MLIPBackend):
    """Records calls; overrides the _impl hooks like the real backends do."""

    backend = "stub"

    def __init__(self):
        super().__init__()
        self.score_calls = 0
        self.relax_calls = 0

    def load(self, device: str = "cuda") -> None:
        self.device = device

    def _score_impl(self, payload: dict) -> dict:
        self.score_calls += 1
        n = len(payload["cifs"])
        return {"backend": self.backend, "energies_ev": [-1.0] * n,
                "errors": {}, "wall_s": 0.1}

    def _relax_impl(self, payload: dict) -> dict:
        self.relax_calls += 1
        n = len(payload["cifs"])
        return {"backend": self.backend, "energies_ev": [-2.0] * n,
                "relaxed_cifs": ["cif"] * n, "errors": {}, "batched": True,
                "wall_s": 0.5}


# --- ServiceStats ------------------------------------------------------------


def test_serve_score_records_stats():
    b = _StubBackend()
    b.serve_score({"cifs": ["a", "b", "c"]})
    snap = b.stats_snapshot()
    assert snap["backend"] == "stub"
    score = snap["endpoints"]["score"]
    assert score["requests"] == 1
    assert score["structures"] == 3
    assert score["ok"] == 3
    assert score["per_structure_s"]["n"] == 1


def test_serve_relax_records_batched_flag():
    """Subclasses override _relax_impl, so the wrapper still does accounting."""
    b = _StubBackend()
    b.serve_relax({"cifs": ["a", "b"], "steps": 20, "fmax": 0.1})
    assert b.relax_calls == 1
    relax = b.stats_snapshot()["endpoints"]["relax"]
    assert relax["requests"] == 1
    assert relax["structures"] == 2
    assert relax["batched_requests"] == 1


def test_stats_count_errors_and_missing_energies():
    b = _StubBackend()
    b._score_impl = lambda payload: {  # noqa: SLF001
        "backend": "stub", "energies_ev": [-1.0, None],
        "errors": {"1": "pathological"}, "wall_s": 0.2,
    }
    b.serve_score({"cifs": ["a", "b"]})
    score = b.stats_snapshot()["endpoints"]["score"]
    assert score["ok"] == 1
    assert score["errors"] == 1


def test_load_timed_records_load_seconds():
    b = _StubBackend()
    b.load_timed(device="cpu")
    snap = b.stats_snapshot()
    assert snap["load_s"] is not None and snap["load_s"] >= 0
    assert snap["device"] == "cpu"


def test_gpu_seconds_sum_across_endpoints():
    b = _StubBackend()
    b.serve_score({"cifs": ["a"]})
    b.serve_relax({"cifs": ["a"]})
    snap = b.stats_snapshot()
    total = sum(e["wall_s"] for e in snap["endpoints"].values())
    assert snap["gpu_seconds_busy"] == pytest.approx(total, abs=1e-2)


def test_latency_samples_are_bounded():
    st = core.ServiceStats()
    resp = {"energies_ev": [1.0], "errors": {}}
    for _ in range(core.ServiceStats.MAX_SAMPLES + 50):
        st.record("score", 1, resp, 0.01)
    assert st.snapshot()["endpoints"]["score"]["requests"] == (
        core.ServiceStats.MAX_SAMPLES + 50
    )
    # Percentile window stays capped even though the counters keep climbing.
    assert (
        st.snapshot()["endpoints"]["score"]["per_structure_s"]["n"]
        == core.ServiceStats.MAX_SAMPLES
    )


def test_empty_request_is_harmless():
    """An empty POST /score is how clients probe a server's identity."""
    b = _StubBackend()
    out = b.serve_score({"cifs": []})
    assert out["backend"] == "stub"
    assert b.stats_snapshot()["endpoints"]["score"]["structures"] == 0


def test_stats_expose_autobatcher_memory_scaler():
    b = _StubBackend()
    b._ts_autobatcher = type(
        "Batcher", (),
        {"max_memory_scaler": 1234.5, "memory_scales_with": "n_atoms"},
    )()
    assert b.stats_snapshot()["autobatcher"] == {
        "enabled": True,
        "max_memory_scaler": 1234.5,
        "memory_scales_with": "n_atoms",
    }


def test_equflash_uses_cached_inflight_autobatcher(monkeypatch):
    created = []

    class FakeTorchSim:
        @staticmethod
        def InFlightAutoBatcher(**kwargs):
            batcher = type(
                "Batcher", (),
                {
                    "max_memory_scaler": kwargs["max_memory_scaler"],
                    "memory_scales_with": "n_atoms_x_density",
                },
            )()
            created.append((kwargs, batcher))
            return batcher

    monkeypatch.setenv("MATRL_EQUFLASHV2_MAX_MEMORY_SCALER", "4321.5")
    b = core.EquflashV2Backend()
    b._ts_autobatcher = None
    model = object()
    first = b._autobatcher(FakeTorchSim, model)
    second = b._autobatcher(FakeTorchSim, model)

    assert first is second
    assert len(created) == 1
    assert created[0][0] == {"model": model, "max_memory_scaler": 4321.5}


def test_equflash_prints_first_probe_scaler_once(monkeypatch, capsys):
    class FakeTorchSim:
        @staticmethod
        def InFlightAutoBatcher(**kwargs):
            return type(
                "Batcher", (),
                {
                    "max_memory_scaler": 9876.54321,
                    "memory_scales_with": "n_atoms_x_density",
                },
            )()

    monkeypatch.delenv("MATRL_EQUFLASHV2_MAX_MEMORY_SCALER", raising=False)
    b = core.EquflashV2Backend()
    b._ts_autobatcher = None
    b._autobatcher(FakeTorchSim, object())
    b._print_probed_scaler()
    b._print_probed_scaler()

    output = capsys.readouterr().out
    assert output.count("TorchSim memory probe complete") == 1
    assert "max_memory_scaler=9876.54" in output
    assert "export MATRL_EQUFLASHV2_MAX_MEMORY_SCALER=9876.54" in output


def test_equflash_does_not_report_configured_scaler(monkeypatch, capsys):
    class FakeTorchSim:
        @staticmethod
        def InFlightAutoBatcher(**kwargs):
            return type(
                "Batcher", (),
                {
                    "max_memory_scaler": kwargs["max_memory_scaler"],
                    "memory_scales_with": "n_atoms_x_density",
                },
            )()

    monkeypatch.setenv("MATRL_EQUFLASHV2_MAX_MEMORY_SCALER", "4321.5")
    b = core.EquflashV2Backend()
    b._ts_autobatcher = None
    b._autobatcher(FakeTorchSim, object())
    b._print_probed_scaler()

    assert capsys.readouterr().out == ""


def test_backend_serializes_concurrent_model_execution():
    """FastAPI threads must queue behind the one model/GPU owner."""
    b = _StubBackend()
    active = 0
    peak_active = 0
    state_lock = threading.Lock()

    def slow_relax(payload: dict) -> dict:
        nonlocal active, peak_active
        with state_lock:
            active += 1
            peak_active = max(peak_active, active)
        time.sleep(0.05)
        with state_lock:
            active -= 1
        return {
            "backend": "stub",
            "energies_ev": [-2.0],
            "relaxed_cifs": ["cif"],
            "errors": {},
            "batched": True,
        }

    b._relax_impl = slow_relax  # noqa: SLF001
    threads = [
        threading.Thread(target=b.serve_relax, args=({"cifs": [str(i)]},))
        for i in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert peak_active == 1
    assert b.stats_snapshot()["endpoints"]["relax"]["requests"] == 4


def test_every_registered_backend_overrides_impl_hooks():
    """Guard against a backend overriding serve_relax again: that would make
    its work invisible to the timing accounting."""
    for name, factory in core.BACKENDS.items():
        cls = type(factory())
        assert cls.serve_relax is core.MLIPBackend.serve_relax, (
            f"{name} overrides serve_relax; override _relax_impl instead"
        )
        assert cls.serve_score is core.MLIPBackend.serve_score, (
            f"{name} overrides serve_score; override _score_impl instead"
        )


# --- judge panel -------------------------------------------------------------


sfe = _load("sun_from_eval")


def test_default_judge_panel_excludes_the_training_reward():
    """The test judges must be held out from the model used as RL reward."""
    panel = {b for b, _ in sfe.parse_judges("default")}
    assert panel == {"orb-mpa", "eqv3", "esen"}
    assert "equflashv2" not in panel


def test_parse_judges_forms():
    assert sfe.parse_judges("esen") == [("esen", "http://127.0.0.1:8303")]
    assert sfe.parse_judges("a@http://h:1,b@http://h:2") == [
        ("a", "http://h:1"), ("b", "http://h:2"),
    ]
    with pytest.raises(SystemExit):
        sfe.parse_judges("no-such-backend")


def test_judges_flag_does_not_swallow_run_specs():
    assert sfe._judges_arg(["--judges", "mt:runs/x"]) == ("default", ["mt:runs/x"])
    assert sfe._judges_arg(["--judges=esen", "mt:runs/x"]) == ("esen", ["mt:runs/x"])
    assert sfe._judges_arg(["--judges", "esen", "mt:runs/x"]) == (
        "esen", ["mt:runs/x"],
    )
    assert sfe._judges_arg(["--relax", "mt:runs/x"]) == (
        None, ["--relax", "mt:runs/x"],
    )


def test_consensus_counts():
    flags = {
        "orb-mpa": [{"sun": True}, {"sun": True}, {"sun": False}],
        "eqv3": [{"sun": True}, {"sun": False}, {"sun": False}],
        "esen": [{"sun": True}, {"sun": False}, {"sun": True}],
    }
    c = sfe.consensus_counts(flags)
    assert c["n"] == 3
    assert c["sun_unanimous"] == 1   # only structure 0 passes all three
    assert c["sun_majority"] == 1    # structure 1 has 1/3, structure 2 has 1/3
    assert c["sun_any"] == 3
    assert c["sun_per_judge"] == {"orb-mpa": 2, "eqv3": 1, "esen": 2}
