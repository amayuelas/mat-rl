"""Framework-free core of the MLIP scoring/relaxation service.

Extracted from scripts/modal_mlip_server.py so the same backend code can run
either inside Modal containers (scripts/modal_mlip_server.py, the thin
wrapper) or on a bare cluster GPU behind a plain FastAPI/uvicorn process
(scripts/local_mlip_server.py). This module imports NO modal and NO fastapi:
only stdlib at import time; heavy deps (ase, torch, torch-sim, orb-models,
fairchem) are imported lazily inside methods, exactly as before.

Request/response contract (unchanged from the Modal service):

  serve_score({"cifs": [...]})
      -> {"backend", "energies_ev": [float|None,...], "errors": {"<i>": msg},
          "wall_s": float}
  serve_relax({"cifs": [...], "steps": 500, "fmax": 0.02})
      -> {"backend", "energies_ev", "relaxed_cifs": [str|None,...],
          "errors", "batched": bool, "wall_s": float}

PLaID-exact defaults: steps=500, fmax=0.02, FIRE + Frechet cell filter.
The service returns RAW total energies (eV) + relaxed structures only;
formation energy / e_above_hull stay in matrl (MPConvexHullCache).

Backends (see BACKENDS registry at the bottom):
  orb      orb_v3_conservative_inf_omat  (torch-sim batched relax)
  orb-mpa  orb_v3_conservative_inf_mpa   (MP-hull-comparable variant)
  eqv3     equiformer_v3 fork, OCPCalculator (serial relax only)
  eqv2     fairchem-1.10 eqV2_86M_omat_mp_salex (torch-sim batched)
  esen     fairchem-1.10 esen_30m_oam           (torch-sim batched)

Each backend: load(device="cuda") once, then serve_score/serve_relax per
request. Device notes: "cuda" uses the default GPU; for a reserved GPU on a
shared cluster host prefer CUDA_VISIBLE_DEVICES=7 with --device cuda (most
robust), though --device cuda:7 also works: load() calls
torch.cuda.set_device() so lazily-built torch-sim models land on the same
device as the calculator.
"""

from __future__ import annotations

import os
import time


def _hf_download(repo: str, filename: str, token: str | None) -> str:
    """hf_hub_download with a direct-URL fallback (mirrors modal_bench_mlips.py)."""
    import huggingface_hub
    from huggingface_hub import hf_hub_download

    print(f"huggingface_hub {huggingface_hub.__version__}; downloading {repo}/{filename}")
    try:
        return hf_hub_download(repo, filename, token=token)
    except Exception as ex:  # noqa: BLE001
        # Log the true cause (LocalEntryNotFoundError hides it), then fall
        # back to a direct authenticated download.
        cause = ex
        while cause is not None:
            print(f"  hf_hub_download failure chain: {type(cause).__name__}: {cause}")
            cause = cause.__cause__
        import urllib.request

        url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
        # Under Modal this resolves to /root/.cache/huggingface (the mounted
        # volume) exactly as before; on a cluster export HF_HOME so it lands
        # on /share instead of the local disk.
        cache_root = os.environ.get(
            "HF_HOME", os.path.expanduser("~/.cache/huggingface")
        )
        dest = os.path.join(
            cache_root, "direct", repo.replace("/", "__"), filename
        )
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if not (os.path.isfile(dest) and os.path.getsize(dest) > 1_000_000):
            req = urllib.request.Request(url)
            if token:
                req.add_header("Authorization", f"Bearer {token}")
            print(f"  fallback: direct download {url}")
            with urllib.request.urlopen(req) as r, open(dest + ".part", "wb") as f:
                while True:
                    chunk = r.read(1 << 22)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(dest + ".part", dest)
        return dest


def _atoms_from_cif(cif: str):
    import io

    from ase.io import read

    return read(io.StringIO(cif), format="cif")


def _cif_from_atoms(atoms) -> str:
    import io

    from ase.io import write

    # Recent ASE CIF writers emit bytes; older ones emit str. Support both.
    buf = io.BytesIO()
    try:
        write(buf, atoms, format="cif")
        return buf.getvalue().decode("utf-8")
    except TypeError:
        sbuf = io.StringIO()
        write(sbuf, atoms, format="cif")
        return sbuf.getvalue()


def _prescreen(atoms, max_atoms: int = 128) -> str | None:
    """Cheap pathological-cell guard (mirrors matrl.evaluators.guards)."""
    try:
        n = len(atoms)
        if n < 1 or n > max_atoms:
            return f"n_atoms={n} outside (0, {max_atoms}]"
        vol = atoms.get_volume()
        if not (0.5 < vol / n < 500):
            return f"volume/atom={vol / n:.1f} pathological"
    except Exception as e:  # noqa: BLE001
        return f"prescreen failed: {e}"
    return None


def _pin_cuda_device(device: str) -> None:
    """Make a 'cuda:N' device string stick for libraries that only expose a
    cpu/gpu switch (OCPCalculator, torch-sim FairChemModel): set the process
    default CUDA device so '.to("cuda")' resolves to the reserved GPU."""
    if device.startswith("cuda:"):
        import torch

        torch.cuda.set_device(torch.device(device))



def _figshare_download(url: str, dest_name: str) -> str:
    """Download a figshare file once into the (HF_HOME-based) cache dir."""
    cache_root = os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
        "figshare",
    )
    dest = os.path.join(cache_root, dest_name)
    os.makedirs(cache_root, exist_ok=True)
    if os.path.isfile(dest) and os.path.getsize(dest) > 1_000_000:
        return dest
    import urllib.request

    print(f"downloading {url} -> {dest}")
    with urllib.request.urlopen(url) as r, open(dest + ".part", "wb") as f:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
    if os.path.getsize(dest + ".part") < 1_000_000:
        raise RuntimeError(
            f"figshare download too small ({os.path.getsize(dest + '.part')} B)"
            " — likely a WAF challenge page; use the api.figshare.com URL"
        )
    os.replace(dest + ".part", dest)
    return dest


class MLIPBackend:
    """Backend-agnostic request handling; subclasses provide calc + relax."""

    backend = "base"

    def load(self, device: str = "cuda") -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def serve_score(self, payload: dict) -> dict:
        cifs = payload["cifs"]
        energies: list[float | None] = [None] * len(cifs)
        errors: dict[str, str] = {}
        t0 = time.perf_counter()
        for i, cif in enumerate(cifs):
            try:
                atoms = _atoms_from_cif(cif)
                bad = _prescreen(atoms)
                if bad:
                    errors[str(i)] = bad
                    continue
                atoms.calc = self.calc
                energies[i] = float(atoms.get_potential_energy())
            except Exception as e:  # noqa: BLE001
                errors[str(i)] = str(e)[:300]
        return {
            "backend": self.backend,
            "energies_ev": energies,
            "errors": errors,
            "wall_s": time.perf_counter() - t0,
        }

    def serve_relax(self, payload: dict) -> dict:
        return self._serve_relax_serial(payload)

    def _serve_relax_serial(self, payload: dict) -> dict:
        from ase.filters import FrechetCellFilter
        from ase.optimize import FIRE

        # PLaID-exact serial relax: FIRE + FrechetCellFilter, fmax=0.02,
        # steps=500 (evals/new_relaxation_test.py).
        cifs = payload["cifs"]
        steps = int(payload.get("steps", 500))
        fmax = float(payload.get("fmax", 0.02))
        energies: list[float | None] = [None] * len(cifs)
        relaxed: list[str | None] = [None] * len(cifs)
        errors: dict[str, str] = {}
        t0 = time.perf_counter()
        for i, cif in enumerate(cifs):
            try:
                atoms = _atoms_from_cif(cif)
                bad = _prescreen(atoms)
                if bad:
                    errors[str(i)] = bad
                    continue
                atoms.calc = self.calc
                dyn = FIRE(FrechetCellFilter(atoms), logfile=None)
                dyn.run(fmax=fmax, steps=steps)
                energies[i] = float(atoms.get_potential_energy())
                relaxed[i] = _cif_from_atoms(atoms)
            except Exception as e:  # noqa: BLE001
                errors[str(i)] = str(e)[:300]
        return {
            "backend": self.backend,
            "energies_ev": energies,
            "relaxed_cifs": relaxed,
            "errors": errors,
            "batched": False,
            "wall_s": time.perf_counter() - t0,
        }


class OrbBackend(MLIPBackend):
    """ORB v3 (torch-sim batched relax).

    MP-hull note: the omat variant is raw-OMat24-referenced and sits a
    measured ~85 meV/atom off eSEN-OAM / MPtrj-referenced models on the
    qwen_7b set. For matrl's MP-hull e_above_hull use the mpa variant
    ("orb-mpa" in the registry) — MPtrj+sAlex reference.
    """

    def __init__(
        self,
        backend: str = "orb",
        orb_variant: str = "orb_v3_conservative_inf_omat",
    ):
        self.backend = backend
        self.orb_variant = orb_variant

    def load(self, device: str = "cuda") -> None:
        _pin_cuda_device(device)
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.inference.calculator import ORBCalculator

        self.device = device
        loaded = getattr(pretrained, self.orb_variant)(
            device=device, precision="float32-high"
        )
        self.orbff, self.adapter = loaded if isinstance(loaded, tuple) else (loaded, None)
        self.calc = (
            ORBCalculator(self.orbff, atoms_adapter=self.adapter, device=device)
            if self.adapter is not None
            else ORBCalculator(self.orbff, device=device)
        )

    def serve_relax(self, payload: dict) -> dict:
        """Batched relax via torch-sim; falls back to serial ASE on failure.

        Settings mirror PLaID e_above_hull_batched.py exactly (max_steps=500,
        fmax=0.02, frechet cell FIRE). Deliberate deviation: autobatcher=False
        instead of InFlightAutoBatcher — our request batches are <=512 small
        cells that fit one GPU batch, and the auto memory-probe costs ~60-90 s
        of paid GPU time per cold call (PLaID amortized it over 10k rows).
        """
        import torch_sim as ts

        cifs = payload["cifs"]
        steps = int(payload.get("steps", 500))
        fmax = float(payload.get("fmax", 0.02))
        t0 = time.perf_counter()
        atoms_list, idx_map, errors = [], [], {}
        for i, cif in enumerate(cifs):
            try:
                atoms = _atoms_from_cif(cif)
                bad = _prescreen(atoms)
                if bad:
                    errors[str(i)] = bad
                    continue
                atoms_list.append(atoms)
                idx_map.append(i)
            except Exception as e:  # noqa: BLE001
                errors[str(i)] = str(e)[:300]

        energies: list[float | None] = [None] * len(cifs)
        relaxed: list[str | None] = [None] * len(cifs)
        if not atoms_list:
            return {"backend": self.backend, "energies_ev": energies,
                    "relaxed_cifs": relaxed, "errors": errors,
                    "batched": False, "wall_s": time.perf_counter() - t0}
        try:
            from torch_sim.models.orb import OrbModel

            # Same constructor cascade as the benchmark (the adapter kwarg is
            # required with orb-models 0.6 — omitting it broke batching).
            model = None
            for kwargs in (
                {"model": self.orbff, "atoms_adapter": self.adapter,
                 "device": self.device},
                {"model": self.orbff, "device": self.device},
            ):
                if "atoms_adapter" in kwargs and self.adapter is None:
                    continue
                try:
                    model = OrbModel(**kwargs)
                    break
                except TypeError:
                    continue
            if model is None:
                raise TypeError("no OrbModel constructor signature matched")
            # torch-sim >=0.6: Optimizer.fire + CellFilter.frechet. Older
            # torch-sim (PLaID-era, pre-cell_filters module): frechet_cell_fire.
            try:
                from torch_sim.optimizers.cell_filters import CellFilter

                optimizer_kwargs = dict(
                    optimizer=ts.Optimizer.fire,
                    init_kwargs={"cell_filter": CellFilter.frechet},
                )
            except (ImportError, AttributeError):
                optimizer_kwargs = dict(optimizer=ts.frechet_cell_fire)
            final = ts.optimize(
                system=atoms_list,
                model=model,
                convergence_fn=ts.generate_force_convergence_fn(fmax),
                autobatcher=False,
                max_steps=steps,
                **optimizer_kwargs,
            )
            for j, (e, a) in enumerate(zip(final.energy, final.to_atoms())):
                energies[idx_map[j]] = float(e)
                relaxed[idx_map[j]] = _cif_from_atoms(a)
            return {"backend": self.backend, "energies_ev": energies,
                    "relaxed_cifs": relaxed, "errors": errors,
                    "batched": True, "wall_s": time.perf_counter() - t0}
        except Exception as e:  # noqa: BLE001
            errors["__batch__"] = f"torch-sim batch failed, fell back: {str(e)[:200]}"
            out = self._serve_relax_serial(payload)
            out["errors"].update(errors)
            return out


class Eqv3Backend(MLIPBackend):
    backend = "eqv3"

    def load(self, device: str = "cuda") -> None:
        _pin_cuda_device(device)
        from huggingface_hub import hf_hub_download

        ckpt = hf_hub_download(
            "mirror-physics/equiformer_v3",
            f"checkpoint/{os.environ.get('EQV3_CKPT', 'omat24-mptrj-salex_gradient.pt')}",
            token=os.environ.get("HF_TOKEN"),
        )
        from fairchem.core.common.relaxation.ase_utils import OCPCalculator

        self.calc = OCPCalculator(checkpoint_path=ckpt, cpu=(device == "cpu"))

    def serve_relax(self, payload: dict) -> dict:
        # eqv3's forked stack has no working torch-sim pairing yet: serial.
        return self._serve_relax_serial(payload)


class Fairchem1Backend(MLIPBackend):
    """fairchem-1.10 (PLaID-pinned) stack: eqv2 and esen checkpoints.

    ckpt_file is a file inside the gated fairchem/OMAT24 repo (needs
    HF_TOKEN); max_memory_scaler is PLaID's pre-estimated value, which lets
    InFlightAutoBatcher skip the slow auto memory probe.
    """

    def __init__(self, backend: str, ckpt_file: str, max_memory_scaler: float):
        self.backend = backend
        self.ckpt_file = ckpt_file
        self.max_memory_scaler = max_memory_scaler

    def load(self, device: str = "cuda") -> None:
        _pin_cuda_device(device)
        self.ckpt_path = _hf_download(
            "fairchem/OMAT24", self.ckpt_file, os.environ.get("HF_TOKEN")
        )
        from fairchem.core.common.relaxation.ase_utils import OCPCalculator

        cpu = device == "cpu"
        self.calc = OCPCalculator(checkpoint_path=self.ckpt_path, cpu=cpu)
        self._cpu = cpu
        self._ts_model = None  # torch-sim FairChemModel, built on first /relax

    def serve_relax(self, payload: dict) -> dict:
        """Batched relax via torch-sim; falls back to serial ASE on failure.

        Mirrors PLaID evals/e_above_hull_batched.py exactly: old torch-sim
        API (ts.frechet_cell_fire), max_steps=500, fmax=0.02, and an
        InFlightAutoBatcher seeded with PLaID's pre-estimated
        max_memory_scaler (skips the slow auto memory probe). Includes
        PLaID's "expanded size" fallback: prescreen every structure with a
        single forward pass, drop the offenders, retry the batch once.
        """
        import torch_sim as ts

        cifs = payload["cifs"]
        steps = int(payload.get("steps", 500))
        fmax = float(payload.get("fmax", 0.02))
        t0 = time.perf_counter()
        atoms_list, idx_map, errors = [], [], {}
        for i, cif in enumerate(cifs):
            try:
                atoms = _atoms_from_cif(cif)
                bad = _prescreen(atoms)
                if bad:
                    errors[str(i)] = bad
                    continue
                atoms_list.append(atoms)
                idx_map.append(i)
            except Exception as e:  # noqa: BLE001
                errors[str(i)] = str(e)[:300]

        energies: list[float | None] = [None] * len(cifs)
        relaxed: list[str | None] = [None] * len(cifs)
        if not atoms_list:
            return {"backend": self.backend, "energies_ev": energies,
                    "relaxed_cifs": relaxed, "errors": errors,
                    "batched": False, "wall_s": time.perf_counter() - t0}
        try:
            from torch_sim.models.fairchem import FairChemModel

            if self._ts_model is None:
                self._ts_model = FairChemModel(
                    model=self.ckpt_path, cpu=self._cpu, compute_stress=True
                )
            model = self._ts_model
            optimize_kwargs = dict(
                model=model,
                optimizer=ts.frechet_cell_fire,  # old torch-sim API (PLaID-era)
                convergence_fn=ts.generate_force_convergence_fn(fmax),
                max_steps=steps,
            )

            def run_batch(batch):
                return ts.optimize(
                    system=batch,
                    autobatcher=ts.InFlightAutoBatcher(
                        model=model, max_memory_scaler=self.max_memory_scaler
                    ),
                    **optimize_kwargs,
                )

            try:
                final = run_batch(atoms_list)
            except RuntimeError as e:
                if "expanded size" not in str(e):
                    raise
                # PLaID fallback: one forward pass per structure to find the
                # offenders, drop them, retry the whole batch once.
                good_atoms, good_idx = [], []
                for atoms, orig_i in zip(atoms_list, idx_map):
                    try:
                        state = ts.initialize_state(atoms, model.device, model.dtype)
                        model(state)
                        good_atoms.append(atoms)
                        good_idx.append(orig_i)
                    except RuntimeError as fe:
                        errors[str(orig_i)] = f"fails forward pass: {str(fe)[:200]}"
                if not good_atoms:
                    raise
                atoms_list, idx_map = good_atoms, good_idx
                final = run_batch(atoms_list)
            for j, (e, a) in enumerate(zip(final.energy, final.to_atoms())):
                energies[idx_map[j]] = float(e)
                relaxed[idx_map[j]] = _cif_from_atoms(a)
            return {"backend": self.backend, "energies_ev": energies,
                    "relaxed_cifs": relaxed, "errors": errors,
                    "batched": True, "wall_s": time.perf_counter() - t0}
        except Exception as e:  # noqa: BLE001
            errors["__batch__"] = f"torch-sim batch failed, fell back: {str(e)[:200]}"
            out = self._serve_relax_serial(payload)
            out["errors"].update(errors)
            return out



class EquflashV2Backend(MLIPBackend):
    """Samsung GGNN EquFlashV2, OAM checkpoint ("equflashv2").

    Optimized EquiformerV2-family MLFF (cuequivariance-accelerated tensor
    products; the flashTP submodule lives on Samsung-internal git and is not
    publicly clonable, so the public cuequivariance kernels are used).
    OAM training data -> MP-hull-compatible reference like eSEN-OAM.
    Stack: python 3.12, torch 2.9.1 cu126, fairchem-core 1.10 (no-deps),
    torch-sim 0.6.0 via the repo's GgnnModel wrapper (README-tested pairing).
    """

    backend = "equflashv2"
    CKPT_URL = os.environ.get(
        "EQUFLASHV2_URL", "https://api.figshare.com/v2/file/download/65435007"
    )

    def load(self, device: str = "cuda") -> None:
        _pin_cuda_device(device)
        self.device = device
        self.ckpt = _figshare_download(self.CKPT_URL, "equflashv2-OAM.pt")
        from GGNN.common.calculator import UCalculator

        self.calc = UCalculator(checkpoint_path=self.ckpt, cpu=(device == "cpu"))

    def serve_relax(self, payload: dict) -> dict:
        """Batched relax via the repo's torch-sim GgnnModel wrapper;
        serial-ASE fallback on failure (same contract as OrbBackend)."""
        import torch_sim as ts

        cifs = payload["cifs"]
        steps = int(payload.get("steps", 500))
        fmax = float(payload.get("fmax", 0.02))
        t0 = time.perf_counter()
        atoms_list, idx_map, errors = [], [], {}
        for i, cif in enumerate(cifs):
            try:
                atoms = _atoms_from_cif(cif)
                bad = _prescreen(atoms)
                if bad:
                    errors[str(i)] = bad
                    continue
                atoms_list.append(atoms)
                idx_map.append(i)
            except Exception as e:  # noqa: BLE001
                errors[str(i)] = str(e)[:300]

        energies: list[float | None] = [None] * len(cifs)
        relaxed: list[str | None] = [None] * len(cifs)
        if not atoms_list:
            return {"backend": self.backend, "energies_ev": energies,
                    "relaxed_cifs": relaxed, "errors": errors,
                    "batched": False, "wall_s": time.perf_counter() - t0}
        try:
            import torch

            from GGNN.common.torchsim_model import GgnnModel
            from torch_sim.optimizers.cell_filters import CellFilter

            model = GgnnModel(
                model=self.ckpt,
                device=torch.device(self.device),
                dtype=torch.float32,
                compute_forces=True,
                compute_stress=True,
            )
            final = ts.optimize(
                system=atoms_list,
                model=model,
                optimizer=ts.Optimizer.fire,
                init_kwargs={"cell_filter": CellFilter.frechet},
                convergence_fn=ts.generate_force_convergence_fn(fmax),
                autobatcher=False,
                max_steps=steps,
            )
            for j, (e, a) in enumerate(zip(final.energy, final.to_atoms())):
                energies[idx_map[j]] = float(e)
                relaxed[idx_map[j]] = _cif_from_atoms(a)
            return {"backend": self.backend, "energies_ev": energies,
                    "relaxed_cifs": relaxed, "errors": errors,
                    "batched": True, "wall_s": time.perf_counter() - t0}
        except Exception as e:  # noqa: BLE001
            errors["__batch__"] = f"torch-sim batch failed, fell back: {str(e)[:200]}"
            out = self._serve_relax_serial(payload)
            out["errors"].update(errors)
            return out


BACKENDS = {
    "equflashv2": lambda: EquflashV2Backend(),
    "orb": lambda: OrbBackend("orb", "orb_v3_conservative_inf_omat"),
    "orb-mpa": lambda: OrbBackend("orb-mpa", "orb_v3_conservative_inf_mpa"),
    "eqv3": lambda: Eqv3Backend(),
    "eqv2": lambda: Fairchem1Backend(
        "eqv2", "eqV2_86M_omat_mp_salex.pt",
        26002.31,  # PLaID pre-estimate (85% of measured)
    ),
    "esen": lambda: Fairchem1Backend(
        "esen", "esen_30m_oam.pt",
        25402.31,  # PLaID pre-estimate
    ),
}
