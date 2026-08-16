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
from types import SimpleNamespace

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


def test_relax_work_list_default_is_backend_aware(monkeypatch):
    monkeypatch.delenv("MATRL_MLIP_SERVER_RELAX_MAX_BATCH", raising=False)
    assert _StubBackend()._relax_dispatcher.max_structures == 32
    assert core.OrbBackend("orb-mpa", "fake")._relax_dispatcher.max_structures == 32
    assert core.EquflashV2Backend()._relax_dispatcher.max_structures == 512
    assert (
        core.Fairchem1Backend("esen", "fake", 1.0)
        ._relax_dispatcher.max_structures
        == 512
    )


def test_autobatched_dispatcher_drains_500_queued_structures(monkeypatch):
    """The HTTP layer must not split TorchSim's scheduling backlog at 32."""
    monkeypatch.delenv("MATRL_MLIP_SERVER_RELAX_MAX_BATCH", raising=False)
    dispatcher = core.EquflashV2Backend()._relax_dispatcher
    dispatcher._pending = [
        core._RelaxTicket({
            "cifs": [f"cif-{ticket_i}-{i}" for i in range(100)],
            "steps": 500,
            "fmax": 0.02,
        })
        for ticket_i in range(5)
    ]

    tickets = dispatcher._take_batch()
    payload, sizes = dispatcher._merge(tickets)

    assert sizes == [100] * 5
    assert len(payload["cifs"]) == 500
    assert dispatcher._pending == []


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


def test_indexed_cuda_score_error_is_retryable():
    b = _StubBackend()
    b._score_impl = lambda payload: {  # noqa: SLF001
        "backend": "stub",
        "energies_ev": [None],
        "errors": {"0": "CUDA error: device-side assert triggered"},
    }

    out = b.serve_score({"cifs": ["a"]})

    assert out["retryable"] is True
    assert out["error_code"] == "cuda_context_poisoned"
    assert b.restart_requested is True


def test_indexed_cuda_relax_error_is_retryable(monkeypatch):
    b = _StubBackend()
    b._relax_impl = lambda payload: {  # noqa: SLF001
        "backend": "stub",
        "energies_ev": [None],
        "relaxed_cifs": [None],
        "errors": {"0": "CUDA error: device-side assert triggered"},
    }
    monkeypatch.setattr(core, "_dump_pending_batch", lambda payload: None)
    monkeypatch.setattr(core, "_retain_pending_batch", lambda why: None)

    out = b._execute_relax({"cifs": ["a"]})  # noqa: SLF001

    assert out["retryable"] is True
    assert out["error_code"] == "cuda_context_poisoned"


def test_plain_index_error_is_not_cuda_poison_without_gpu_context():
    assert not core._looks_like_cuda_poison(  # noqa: SLF001
        RuntimeError("index out of bounds")
    )
    assert core._looks_like_cuda_poison(  # noqa: SLF001
        RuntimeError("CUDA kernel index out of bounds")
    )


def test_cuda_poison_is_not_recursively_replayed_in_same_process():
    b = _StubBackend()
    optimize_calls = []

    def optimize(batch):
        optimize_calls.append(list(batch))
        raise RuntimeError("CUDA error: device-side assert triggered")

    with pytest.raises(RuntimeError, match="device-side assert"):
        b._run_relax_subsets(  # noqa: SLF001
            atoms_list=["a", "b", "c"],
            idx_map=[0, 1, 2],
            cifs=["a", "b", "c"],
            steps=500,
            fmax=0.02,
            energies=[None, None, None],
            relaxed=[None, None, None],
            errors={},
            optimize_batch=optimize,
        )

    assert optimize_calls == [["a", "b", "c"]]


def test_cuda_oom_is_split_and_only_failed_singleton_is_lost(
    monkeypatch,
):
    class FakeCudaOOM(RuntimeError):
        pass

    fake_cuda = SimpleNamespace(
        OutOfMemoryError=FakeCudaOOM,
        is_available=lambda: False,
        empty_cache=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))
    monkeypatch.setattr(core, "_cif_from_atoms", lambda atoms: f"relaxed-{atoms}")

    b = _StubBackend()
    b._serve_relax_serial = lambda payload: pytest.fail(  # noqa: SLF001
        "OOM singleton must not be replayed through the same GPU calculator"
    )
    optimize_calls = []

    def optimize(batch):
        optimize_calls.append(list(batch))
        if "bad" in batch:
            raise FakeCudaOOM("allocator exhausted")
        return SimpleNamespace(
            energy=[-1.0] * len(batch),
            to_atoms=lambda: list(batch),
        )

    energies = [None, None, None]
    relaxed = [None, None, None]
    errors = {}
    stats = b._run_relax_subsets(  # noqa: SLF001
        atoms_list=["good-a", "bad", "good-b"],
        idx_map=[0, 1, 2],
        cifs=["good-a", "bad", "good-b"],
        steps=500,
        fmax=0.02,
        energies=energies,
        relaxed=relaxed,
        errors=errors,
        optimize_batch=optimize,
    )

    assert energies == [-1.0, None, -1.0]
    assert relaxed == ["relaxed-good-a", None, "relaxed-good-b"]
    assert "CUDA out of memory" in errors["1"]
    assert stats["batch_split_retries"] == 2
    assert stats["serial_fallbacks"] == 0
    assert optimize_calls == [
        ["good-a", "bad", "good-b"],
        ["good-a"],
        ["bad", "good-b"],
        ["bad"],
        ["good-b"],
    ]


def test_cuda_oom_detection_uses_type_and_exception_chain(monkeypatch):
    class FakeCudaOOM(RuntimeError):
        pass

    fake_cuda = SimpleNamespace(OutOfMemoryError=FakeCudaOOM)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))
    wrapped = RuntimeError("backend wrapper")
    wrapped.__cause__ = FakeCudaOOM("allocation failed")

    assert core._looks_like_cuda_oom(wrapped)  # noqa: SLF001
    assert core._looks_like_cuda_oom(  # noqa: SLF001
        RuntimeError("CUDA error: out of memory")
    )
    assert not core._looks_like_cuda_poison(  # noqa: SLF001
        RuntimeError("CUDA out of memory")
    )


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


def test_equflash_probes_during_startup_when_scaler_is_unset(monkeypatch):
    loaded_states = []
    optimize_calls = []
    model_calls = []

    class FakeModel:
        device = "cpu"
        dtype = "float32"

        def __call__(self, state):
            model_calls.append(state)
            return {"energy": [0.0]}

    class FakeBatcher:
        max_memory_scaler = None
        memory_scales_with = "n_atoms_x_density"

        def load_states(self, state):
            loaded_states.append(state)
            self.max_memory_scaler = 1234.0

    fake_ts = type(
        "FakeTorchSim",
        (),
        {
            "initialize_state": staticmethod(
                lambda atoms, device, dtype: "probe-state"
            ),
            "Optimizer": type("Optimizer", (), {"fire": "fire"}),
            "generate_force_convergence_fn": staticmethod(
                lambda fmax: ("convergence", fmax)
            ),
            "optimize": staticmethod(lambda **kwargs: optimize_calls.append(kwargs)),
        },
    )()
    monkeypatch.setitem(sys.modules, "torch_sim", fake_ts)
    monkeypatch.setitem(
        sys.modules,
        "torch_sim.optimizers.cell_filters",
        type("CellFilters", (), {
            "CellFilter": type("CellFilter", (), {"frechet": "frechet"})
        })(),
    )
    monkeypatch.delenv("MATRL_EQUFLASHV2_MAX_MEMORY_SCALER", raising=False)
    monkeypatch.delenv("MATRL_EQUFLASHV2_PROBE_ON_STARTUP", raising=False)
    b = core.EquflashV2Backend()
    model = FakeModel()
    batcher = FakeBatcher()
    monkeypatch.setattr(b, "_torchsim_model", lambda: model)
    monkeypatch.setattr(b, "_autobatcher", lambda ts, seen_model: batcher)
    monkeypatch.setattr(b, "_print_probed_scaler", lambda: None)

    b.warmup()

    assert loaded_states == ["probe-state"]
    assert batcher.max_memory_scaler == 1234.0
    assert len(optimize_calls) == 2
    assert all(call["autobatcher"] is batcher for call in optimize_calls)
    assert all(call["max_steps"] == 2 for call in optimize_calls)
    assert [len(call["system"][0]) for call in optimize_calls] == [8, 2]
    assert model_calls == ["probe-state", "probe-state"]


def test_equflash_initializes_model_and_batcher_when_scaler_is_configured(monkeypatch):
    loaded_states = []
    optimize_calls = []
    model_calls = []

    class FakeModel:
        device = "cuda"
        dtype = "float32"

        def __call__(self, state):
            model_calls.append(state)
            return {"energy": [0.0]}

    class FakeBatcher:
        max_memory_scaler = 4321.5
        memory_scales_with = "n_atoms_x_density"

        def load_states(self, state):
            loaded_states.append(state)

    fake_ts = type(
        "FakeTorchSim",
        (),
        {
            "initialize_state": staticmethod(
                lambda atoms, device, dtype: "warm-state"
            ),
            "Optimizer": type("Optimizer", (), {"fire": "fire"}),
            "generate_force_convergence_fn": staticmethod(
                lambda fmax: ("convergence", fmax)
            ),
            "optimize": staticmethod(lambda **kwargs: optimize_calls.append(kwargs)),
        },
    )()
    monkeypatch.setitem(sys.modules, "torch_sim", fake_ts)
    monkeypatch.setitem(
        sys.modules,
        "torch_sim.optimizers.cell_filters",
        type("CellFilters", (), {
            "CellFilter": type("CellFilter", (), {"frechet": "frechet"})
        })(),
    )
    monkeypatch.setenv("MATRL_EQUFLASHV2_MAX_MEMORY_SCALER", "4321.5")
    monkeypatch.delenv("MATRL_EQUFLASHV2_PROBE_ON_STARTUP", raising=False)
    b = core.EquflashV2Backend()
    model = FakeModel()
    batcher = FakeBatcher()
    seen_models = []
    monkeypatch.setattr(b, "_torchsim_model", lambda: model)
    monkeypatch.setattr(
        b,
        "_autobatcher",
        lambda ts, seen_model: (seen_models.append(seen_model), batcher)[1],
    )

    b.warmup()

    assert seen_models == [model]
    assert loaded_states == []
    assert len(optimize_calls) == 2
    assert all(call["model"] is model for call in optimize_calls)
    assert all(call["autobatcher"] is batcher for call in optimize_calls)
    assert all(call["optimizer"] == "fire" for call in optimize_calls)
    assert all(
        call["init_kwargs"] == {"cell_filter": "frechet"}
        for call in optimize_calls
    )
    assert all(
        call["convergence_fn"] == ("convergence", 0.02)
        for call in optimize_calls
    )
    assert all(call["max_steps"] == 2 for call in optimize_calls)
    assert [len(call["system"][0]) for call in optimize_calls] == [8, 2]
    assert model_calls == ["warm-state", "warm-state"]


def test_equflash_serial_calculator_is_lazy_and_cached(monkeypatch):
    constructed = []

    class FakeUCalculator:
        def __init__(self, **kwargs):
            constructed.append(kwargs)

    calculator_module = type(
        "CalculatorModule", (), {"UCalculator": FakeUCalculator}
    )()
    monkeypatch.setitem(sys.modules, "GGNN", type("GGNN", (), {})())
    monkeypatch.setitem(sys.modules, "GGNN.common", type("Common", (), {})())
    monkeypatch.setitem(sys.modules, "GGNN.common.calculator", calculator_module)

    b = core.EquflashV2Backend()
    b.device = "cuda"
    b.ckpt = "/cached/equflash.pt"
    b._serial_calc = None

    assert constructed == []
    first = b.calc
    second = b.calc

    assert first is second
    assert constructed == [
        {"checkpoint_path": "/cached/equflash.pt", "cpu": False}
    ]


def test_equflash_scores_batch_with_primary_torchsim_model(monkeypatch):
    model_calls = []

    class FakeEnergyTensor:
        def detach(self):
            return self

        def reshape(self, *shape):
            assert shape == (-1,)
            return self

        def cpu(self):
            return self

        def tolist(self):
            return [-1.5, -3.0]

    class FakeModel:
        device = "cuda"
        dtype = "float32"

        def __call__(self, state):
            model_calls.append(state)
            return {"energy": FakeEnergyTensor()}

    fake_ts = type(
        "FakeTorchSim",
        (),
        {"initialize_state": staticmethod(lambda atoms, device, dtype: list(atoms))},
    )()
    monkeypatch.setitem(sys.modules, "torch_sim", fake_ts)
    monkeypatch.setattr(core, "_atoms_from_cif", lambda cif: cif)
    monkeypatch.setattr(
        core, "_prescreen", lambda atoms, **kwargs: "invalid" if atoms == "bad" else None
    )
    b = core.EquflashV2Backend()
    model = FakeModel()
    monkeypatch.setattr(b, "_torchsim_model", lambda: model)

    out = b._score_impl({"cifs": ["good-a", "bad", "good-b"]})

    assert model_calls == [["good-a", "good-b"]]
    assert out["energies_ev"] == [-1.5, None, -3.0]
    assert out["errors"] == {"1": "invalid"}
    assert out["batched"] is True
    assert out["serial_fallbacks"] == 0


def test_equflash_batch_failure_isolates_only_bad_singleton(monkeypatch):
    optimize_calls = []
    serial_payloads = []

    class FakeFinal:
        def __init__(self, systems):
            self.energy = [-float(i + 1) for i in range(len(systems))]
            self._systems = systems

        def to_atoms(self):
            return list(self._systems)

    class FakeTorchSim:
        class Optimizer:
            fire = "fire"

        @staticmethod
        def generate_force_convergence_fn(fmax):
            return fmax

        @staticmethod
        def optimize(*, system, **kwargs):
            optimize_calls.append(list(system))
            if "bad" in system:
                raise RuntimeError("poisoned structure")
            return FakeFinal(system)

    cell_filters = type(
        "CellFilters",
        (),
        {"CellFilter": type("CellFilter", (), {"frechet": "frechet"})},
    )
    monkeypatch.setitem(sys.modules, "torch_sim", FakeTorchSim)
    monkeypatch.setitem(sys.modules, "torch_sim.optimizers", type("Optim", (), {})())
    monkeypatch.setitem(sys.modules, "torch_sim.optimizers.cell_filters", cell_filters)
    monkeypatch.setattr(core, "_atoms_from_cif", lambda cif: cif)
    monkeypatch.setattr(core, "_prescreen", lambda atoms, **kwargs: None)
    monkeypatch.setattr(core, "_cif_from_atoms", lambda atoms: f"relaxed-{atoms}")

    b = core.EquflashV2Backend()
    monkeypatch.setattr(b, "_torchsim_model", lambda: object())
    monkeypatch.setattr(b, "_autobatcher", lambda ts, model: object())
    monkeypatch.setattr(b, "_print_probed_scaler", lambda: None)

    def serial(payload):
        serial_payloads.append(payload)
        return {
            "backend": "equflashv2",
            "energies_ev": [-9.0],
            "relaxed_cifs": ["relaxed-bad-serial"],
            "errors": {},
            "batched": False,
        }

    monkeypatch.setattr(b, "_serve_relax_serial", serial)
    out = b._relax_impl({
        "cifs": ["good-a", "bad", "good-b"],
        "steps": 20,
        "fmax": 0.1,
    })

    assert optimize_calls[0] == ["good-a", "bad", "good-b"]
    assert serial_payloads == [{"cifs": ["bad"], "steps": 20, "fmax": 0.1}]
    assert out["energies_ev"] == [-1.0, -9.0, -1.0]
    assert out["relaxed_cifs"] == [
        "relaxed-good-a",
        "relaxed-bad-serial",
        "relaxed-good-b",
    ]
    assert out["serial_fallbacks"] == 1
    assert out["batch_split_retries"] == 2
    assert out["errors"] == {}


def test_orb_batch_failure_isolates_only_bad_singleton(monkeypatch):
    optimize_calls = []
    serial_payloads = []

    class FakeFinal:
        def __init__(self, systems):
            self.energy = [-float(i + 1) for i in range(len(systems))]
            self._systems = systems

        def to_atoms(self):
            return list(self._systems)

    class FakeTorchSim:
        class Optimizer:
            fire = "fire"

        @staticmethod
        def generate_force_convergence_fn(fmax):
            return fmax

        @staticmethod
        def optimize(*, system, **kwargs):
            optimize_calls.append(list(system))
            if "bad" in system:
                raise RuntimeError("poisoned ORB structure")
            return FakeFinal(system)

    class FakeOrbModel:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setitem(sys.modules, "torch_sim", FakeTorchSim)
    monkeypatch.setitem(sys.modules, "torch_sim.models", type("Models", (), {})())
    monkeypatch.setitem(
        sys.modules,
        "torch_sim.models.orb",
        type("OrbModule", (), {"OrbModel": FakeOrbModel})(),
    )
    monkeypatch.setitem(sys.modules, "torch_sim.optimizers", type("Optim", (), {})())
    monkeypatch.setitem(
        sys.modules,
        "torch_sim.optimizers.cell_filters",
        type("CellFilters", (), {
            "CellFilter": type("CellFilter", (), {"frechet": "frechet"})
        })(),
    )
    monkeypatch.setattr(core, "_atoms_from_cif", lambda cif: cif)
    monkeypatch.setattr(core, "_prescreen", lambda atoms, **kwargs: None)
    monkeypatch.setattr(core, "_cif_from_atoms", lambda atoms: f"relaxed-{atoms}")

    b = core.OrbBackend("orb-mpa", "fake-variant")
    b.orbff = object()
    b.adapter = object()
    b.device = "cuda"

    def serial(payload):
        serial_payloads.append(payload)
        return {
            "backend": "orb-mpa",
            "energies_ev": [-9.0],
            "relaxed_cifs": ["relaxed-bad-serial"],
            "errors": {},
            "batched": False,
        }

    monkeypatch.setattr(b, "_serve_relax_serial", serial)
    out = b._relax_impl({
        "cifs": ["good-a", "bad", "good-b"],
        "steps": 20,
        "fmax": 0.1,
    })

    assert optimize_calls[0] == ["good-a", "bad", "good-b"]
    assert serial_payloads == [{"cifs": ["bad"], "steps": 20, "fmax": 0.1}]
    assert out["energies_ev"] == [-1.0, -9.0, -1.0]
    assert out["relaxed_cifs"] == [
        "relaxed-good-a",
        "relaxed-bad-serial",
        "relaxed-good-b",
    ]
    assert out["serial_fallbacks"] == 1
    assert out["batch_split_retries"] == 2
    assert list(out["fallback_notes"]) == ["1"]
    assert out["batched"] is True
    assert out["errors"] == {}


def test_esen_batch_failure_isolates_only_bad_singleton(monkeypatch):
    optimize_calls = []
    serial_payloads = []

    class FakeFinal:
        def __init__(self, systems):
            self.energy = [-float(i + 1) for i in range(len(systems))]
            self._systems = systems

        def to_atoms(self):
            return list(self._systems)

    class FakeTorchSim:
        frechet_cell_fire = "frechet-cell-fire"

        @staticmethod
        def generate_force_convergence_fn(fmax):
            return fmax

        @staticmethod
        def InFlightAutoBatcher(**kwargs):
            return ("batcher", kwargs["max_memory_scaler"])

        @staticmethod
        def optimize(*, system, **kwargs):
            optimize_calls.append(list(system))
            if "bad" in system:
                raise RuntimeError("poisoned eSEN structure")
            return FakeFinal(system)

    monkeypatch.setitem(sys.modules, "torch_sim", FakeTorchSim)
    monkeypatch.setitem(sys.modules, "torch_sim.models", type("Models", (), {})())
    monkeypatch.setitem(
        sys.modules,
        "torch_sim.models.fairchem",
        type("FairChemModule", (), {"FairChemModel": object})(),
    )
    monkeypatch.setattr(core, "_atoms_from_cif", lambda cif: cif)
    monkeypatch.setattr(core, "_prescreen", lambda atoms, **kwargs: None)
    monkeypatch.setattr(core, "_cif_from_atoms", lambda atoms: f"relaxed-{atoms}")

    b = core.Fairchem1Backend("esen", "fake.pt", 25402.31)
    b._ts_model = object()
    b._cpu = False
    b.ckpt_path = "/cached/fake.pt"

    def serial(payload):
        serial_payloads.append(payload)
        return {
            "backend": "esen",
            "energies_ev": [-9.0],
            "relaxed_cifs": ["relaxed-bad-serial"],
            "errors": {},
            "batched": False,
        }

    monkeypatch.setattr(b, "_serve_relax_serial", serial)
    out = b._relax_impl({
        "cifs": ["good-a", "bad", "good-b"],
        "steps": 20,
        "fmax": 0.1,
    })

    assert optimize_calls[0] == ["good-a", "bad", "good-b"]
    assert serial_payloads == [{"cifs": ["bad"], "steps": 20, "fmax": 0.1}]
    assert out["energies_ev"] == [-1.0, -9.0, -1.0]
    assert out["relaxed_cifs"] == [
        "relaxed-good-a",
        "relaxed-bad-serial",
        "relaxed-good-b",
    ]
    assert out["serial_fallbacks"] == 1
    assert out["batch_split_retries"] == 2
    assert list(out["fallback_notes"]) == ["1"]
    assert out["batched"] is True
    assert out["errors"] == {}


def test_backend_serializes_concurrent_model_execution():
    """FastAPI threads coalesce while keeping one model/GPU execution owner."""
    b = _StubBackend()
    active = 0
    peak_active = 0
    physical_sizes = []
    state_lock = threading.Lock()

    def slow_relax(payload: dict) -> dict:
        nonlocal active, peak_active
        with state_lock:
            active += 1
            peak_active = max(peak_active, active)
            physical_sizes.append(len(payload["cifs"]))
        time.sleep(0.05)
        with state_lock:
            active -= 1
        return {
            "backend": "stub",
            "energies_ev": [-2.0] * len(payload["cifs"]),
            "relaxed_cifs": list(payload["cifs"]),
            "errors": {},
            "batched": True,
        }

    b._relax_impl = slow_relax
    threads = [
        threading.Thread(target=b.serve_relax, args=({"cifs": [str(i)]},))
        for i in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert peak_active == 1
    snapshot = b.stats_snapshot()
    # The first request starts immediately; requests arriving during it become
    # one following backend work list.
    assert sum(physical_sizes) == 4
    assert len(physical_sizes) < 4
    assert snapshot["endpoints"]["relax"]["requests"] == len(physical_sizes)
    assert snapshot["endpoints"]["relax"]["structures"] == 4
    assert snapshot["relax_dispatcher"]["logical_requests"] == 4
    assert snapshot["relax_dispatcher"]["max_requests_per_batch"] > 1
    assert snapshot["relax_dispatcher"]["max_batch_structures_observed"] > 1


def test_dispatcher_demultiplexes_results_and_error_indices():
    b = _StubBackend()
    first_started = threading.Event()
    release_first = threading.Event()
    call = 0

    def controlled_relax(payload: dict) -> dict:
        nonlocal call
        call += 1
        if call == 1:
            first_started.set()
            release_first.wait(timeout=2)
        n = len(payload["cifs"])
        return {
            "backend": "stub",
            "energies_ev": [float(i) for i in range(n)],
            "relaxed_cifs": [f"relaxed-{cif}" for cif in payload["cifs"]],
            "errors": {"1": "bad second member"} if n > 1 else {},
            "fallback_notes": {"1": "serial recovery"} if n > 1 else {},
            "batched": True,
        }

    b._relax_impl = controlled_relax
    outputs = [None, None, None]

    def submit(i: int):
        outputs[i] = b.serve_relax(
            {"cifs": [f"cif-{i}"], "steps": 20, "fmax": 0.1}
        )

    first = threading.Thread(target=submit, args=(0,))
    first.start()
    assert first_started.wait(timeout=2)
    later = [threading.Thread(target=submit, args=(i,)) for i in (1, 2)]
    for thread in later:
        thread.start()
    deadline = time.time() + 2
    while b.stats_snapshot()["relax_dispatcher"]["pending_requests"] < 2:
        assert time.time() < deadline
        time.sleep(0.005)
    release_first.set()
    first.join()
    for thread in later:
        thread.join()

    assert outputs[0]["coalesced_requests"] == 1
    assert outputs[1]["coalesced_requests"] == 2
    assert outputs[2]["coalesced_requests"] == 2
    assert outputs[1]["relaxed_cifs"] == ["relaxed-cif-1"]
    assert outputs[1]["errors"] == {}
    assert outputs[2]["errors"] == {"0": "bad second member"}
    assert outputs[1]["fallback_notes"] == {}
    assert outputs[2]["fallback_notes"] == {"0": "serial recovery"}


def test_dispatcher_settles_ticket_when_response_splitting_fails():
    b = _StubBackend()
    b._relax_impl = lambda payload: None  # noqa: SLF001

    out = b.serve_relax({"cifs": ["a"], "steps": 20, "fmax": 0.1})

    assert out["error_code"] == "worker_failed"
    assert out["retryable"] is True
    assert "dispatcher failed" in out["errors"]["__batch__"]


def test_dispatcher_requests_process_restart_for_cuda_poison(monkeypatch):
    b = _StubBackend()
    reasons = []
    b.set_restart_callback(reasons.append)
    monkeypatch.setattr(core, "_dump_pending_batch", lambda payload: None)
    monkeypatch.setattr(core, "_retain_pending_batch", lambda why: None)

    def poison(payload):
        raise RuntimeError("CUDA error: device-side assert triggered")

    b._relax_impl = poison
    out = b.serve_relax({"cifs": ["bad"], "steps": 20, "fmax": 0.1})
    b._relax_dispatcher._worker.join(timeout=1)  # noqa: SLF001

    assert out["error_code"] == "cuda_context_poisoned"
    assert out["retryable"] is True
    assert b.restart_requested is True
    assert len(reasons) == 1 and "device-side assert" in reasons[0]


def test_restart_quarantines_already_accepted_queued_tickets():
    b = _StubBackend()
    ticket = core._RelaxTicket({"cifs": ["a"]})  # noqa: SLF001
    b._relax_dispatcher._pending.append(ticket)  # noqa: SLF001

    b.request_restart("test fatal GPU failure")

    assert ticket.done.wait(timeout=1)
    assert ticket.response["error_code"] == "server_restarting"
    assert ticket.response["retryable"] is True
    assert b._relax_dispatcher._pending == []  # noqa: SLF001


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_dispatcher_fatal_base_exception_settles_then_restarts(monkeypatch):
    b = _StubBackend()
    reasons = []
    b.set_restart_callback(reasons.append)
    monkeypatch.setattr(core, "_dump_pending_batch", lambda payload: None)
    monkeypatch.setattr(core, "_retain_pending_batch", lambda why: None)

    def fatal(payload):
        raise SystemExit("fatal worker exit")

    b._relax_impl = fatal
    out = b.serve_relax({"cifs": ["a"], "steps": 20, "fmax": 0.1})
    b._relax_dispatcher._worker.join(timeout=1)  # noqa: SLF001

    assert out["error_code"] == "server_restarting"
    assert out["retryable"] is True
    assert b.restart_requested is True
    assert len(reasons) == 1 and "SystemExit" in reasons[0]


def test_dispatcher_restarts_a_dead_worker_thread():
    b = _StubBackend()
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    b._relax_dispatcher._worker = dead  # noqa: SLF001

    out = b.serve_relax({"cifs": ["a"], "steps": 20, "fmax": 0.1})

    assert out["energies_ev"] == [-2.0]
    assert b._relax_dispatcher._worker.is_alive()  # noqa: SLF001


def test_dispatcher_applies_bounded_backpressure(monkeypatch):
    monkeypatch.setenv("MATRL_MLIP_SERVER_RELAX_MAX_BATCH", "2")
    monkeypatch.setenv("MATRL_MLIP_SERVER_RELAX_QUEUE_CAPACITY", "2")
    b = _StubBackend()
    started = threading.Event()
    release = threading.Event()

    def blocked_relax(payload: dict) -> dict:
        started.set()
        release.wait(timeout=2)
        n = len(payload["cifs"])
        return {
            "backend": "stub",
            "energies_ev": [-2.0] * n,
            "relaxed_cifs": list(payload["cifs"]),
            "errors": {},
            "batched": True,
        }

    b._relax_impl = blocked_relax
    first = threading.Thread(target=b.serve_relax, args=({"cifs": ["active"]},))
    first.start()
    assert started.wait(timeout=2)
    second = threading.Thread(target=b.serve_relax, args=({"cifs": ["queued"]},))
    second.start()
    deadline = time.time() + 2
    while b.stats_snapshot()["relax_dispatcher"]["queued_structures"] < 1:
        assert time.time() < deadline
        time.sleep(0.005)

    rejected = b.serve_relax({"cifs": ["overflow-a", "overflow-b"]})
    assert rejected["error_code"] == "queue_full"
    assert rejected["retryable"] is True
    assert b.stats_snapshot()["relax_dispatcher"]["rejected_requests"] == 1

    release.set()
    first.join()
    second.join()


def test_element_capability_is_backend_specific():
    from ase import Atoms

    equflash = core.EquflashV2Backend()
    orb = core.OrbBackend("orb-mpa", "fake")

    for symbol in ("Ac", "Th", "Pa", "U", "Np", "Pu"):
        atoms = Atoms(symbol, positions=[[0, 0, 0]], cell=[4, 4, 4], pbc=True)
        assert equflash._prescreen(atoms) is None

    for symbol in ("Po", "At", "Rn", "Fr", "Ra", "Mt", "Hs"):
        atoms = Atoms(symbol, positions=[[0, 0, 0]], cell=[4, 4, 4], pbc=True)
        assert "unsupported element" in equflash._prescreen(atoms)
        assert orb._prescreen(atoms) is None

    assert equflash.stats_snapshot()["supported_atomic_numbers"] == [
        *range(1, 84),
        *range(89, 95),
    ]


@pytest.mark.parametrize(
    ("model_config", "expected"),
    [
        ({"type_map": {1: 0, 8: 1, 92: 2}}, frozenset({1, 8, 92})),
        ({"max_num_elements": 90}, frozenset(range(1, 90))),
        ({"max_num_elements": 128}, frozenset(range(1, 119))),
    ],
)
def test_checkpoint_capability_is_derived_from_model_config(
    monkeypatch, model_config, expected
):
    import torch

    monkeypatch.setattr(
        torch,
        "load",
        lambda *args, **kwargs: {"config": {"model": model_config}},
    )

    assert core._checkpoint_supported_atomic_numbers("fake.pt") == expected


@pytest.mark.asyncio
async def test_remote_judge_aborts_on_infrastructure_failure():
    class FailedEvaluator:
        async def relax_score(self, structure, **kwargs):
            return {
                "relaxed_structure": structure,
                "e_above_hull": float("nan"),
                "failure_kind": "infrastructure",
                "error_code": "relax_failed",
                "error": "server disconnected after retries",
            }

    with pytest.raises(RuntimeError, match="infrastructure failure"):
        await sfe.remote_relax_and_score_all([object()], FailedEvaluator())


def test_load_timed_warms_before_marking_load_complete():
    b = _StubBackend()
    order = []
    b.load = lambda device="cuda": order.append("load")
    b.warmup = lambda: order.append("warmup")

    b.load_timed(device="cpu")

    assert order == ["load", "warmup"]
    assert b.stats_snapshot()["load_s"] is not None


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


def test_judge_relaxation_protocol_is_at_least_as_deep_as_the_reward():
    """The judge must never relax LESS than the reward path.

    Upstream pins both at the full PLaID protocol (500 / 0.02). This fork runs
    a shallower reward (20 / 0.1) because relax is served one structure at a
    time and an ST RL step is 64x8 = 512 rollouts — the deep protocol makes RL
    reward-gated for weeks (see matrl.rubrics.stability.RELAX_STEPS). The judge
    stays at the 200-step cap the published results/RESULTS.md rows were
    produced under.

    Asserting the exact literals would just re-break on every protocol
    decision; what actually must hold is the ordering. A judge shallower than
    the reward would let the policy optimise a converged geometry while being
    scored on a truncated one, which flatters it.
    """
    from matrl.rubrics.stability import RELAX_FMAX, RELAX_STEPS

    assert sfe.RELAX_STEPS >= RELAX_STEPS, (
        f"judge relaxes {sfe.RELAX_STEPS} steps but the reward relaxes "
        f"{RELAX_STEPS} — the judge must be at least as deep"
    )
    assert sfe.RELAX_FMAX <= RELAX_FMAX, (
        f"judge fmax {sfe.RELAX_FMAX} is looser than the reward's {RELAX_FMAX} "
        "— the judge must converge at least as tightly"
    )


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
