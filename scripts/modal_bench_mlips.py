"""Benchmark candidate MLIPs for the matrl reward engine on Modal GPUs.

Adapted from PLaID's evals/e_above_hull_modal.py (Modal fan-out + torch-sim
batched relaxation) — but instead of labeling a CSV, each arm times a fixed
protocol on the same structure set so models are directly comparable:

  - load:      model/calculator construction (once, after image start)
  - single:    per-structure single-point energy (ASE serial) — this is what
               matrl's `evaluate_structure` tool does per call
  - relax:     per-structure FIRE + FrechetCellFilter, capped steps (ASE
               serial) — this is what matrl's stability reward does
  - batched:   torch-sim frechet_cell_fire over ALL structures at once
               (autobatcher) where supported — the throughput ceiling if the
               matrl wrapper were rewritten for batching

Arms (each in its own image; conflicting stacks never collide):
  eqv2    eqV2 86M omat_mp_salex     fairchem-core 1.10 (PLaID pins)
  esen    eSEN 30M OAM               same image as eqv2
  eqv3    EquiformerV3 (omat24-mptrj-salex_gradient) — atomicarchitects fork
  orb     ORB v3 conservative-inf-omat (orb-models)
  chgnet  CHGNet 0.3.x — matrl's current reward engine (baseline)
  mace    MACE-MP-0b medium — matrl's current held-out judge (baseline)

Test set: report-results/validation_r2/*.cif (real DFT-validation artifacts,
<=20 atoms, chemistry-diverse).

Usage (no local GPU needed; uses ~/.modal.toml auth):
    uvx modal run scripts/modal_bench_mlips.py                     # all arms
    uvx modal run scripts/modal_bench_mlips.py --models eqv3       # one arm
    uvx modal run scripts/modal_bench_mlips.py --smoke             # 3 structs
    MATRL_BENCH_GPU=H200 uvx modal run scripts/modal_bench_mlips.py

Results: printed table + JSON under report-results/mlip_bench/.
HF token is read from the local HF CLI login (needed for fairchem/OMAT24).
"""

from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path

import modal

GPU = os.environ.get("MATRL_BENCH_GPU", "A100")
TIMEOUT = 3600
RELAX_FMAX = 0.02

app = modal.App("matrl-mlip-bench")

# HF cache persists across runs so checkpoints download once.
hf_cache = modal.Volume.from_name("matrl-hf-cache", create_if_missing=True)
HF_CACHE_MOUNT = "/root/.cache/huggingface"

# ---------------------------------------------------------------- images ---

# eqV2 + eSEN: PLaID's exact pins (fairchem v1 API + torch-sim).
fairchem1_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.4.0", index_url="https://download.pytorch.org/whl/cu121")
    .run_commands(
        "pip install torch-scatter==2.1.2 torch-sparse==0.6.18 "
        "-f https://data.pyg.org/whl/torch-2.4.0+cu121.html"
    )
    .pip_install(
        "fairchem-core==1.10.0",
        "torch-sim-atomistic>=0.3.0",
        "pymatgen==2025.1.9",
        "numpy==1.26.4",
        "ase",
    )
    # fairchem 1.10 drags in an old huggingface_hub that masks gated-repo
    # auth errors as connection failures; upgrade it last so it wins.
    .pip_install("huggingface_hub>=0.30")
    # OCPCalculator needs scipy.special.sph_harm (removed in scipy 1.15+).
    .pip_install("scipy==1.14.1")
)

# EquiformerV3: the atomicarchitects fork carries its own fairchem-core.
eqv3_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.7.1", "torchvision", "torchaudio")
    .run_commands(
        "git clone --depth 1 https://github.com/atomicarchitects/equiformer_v3.git /root/equiformer_v3",
        "pip install -e /root/equiformer_v3/packages/fairchem-core",
        "pip install torch_geometric",
        "pip install torch_scatter torch_sparse torch_cluster "
        "-f https://data.pyg.org/whl/torch-2.7.0+cu126.html || true",
    )
    .pip_install("pymatgen", "ase", "huggingface_hub")
    # torch-sim 0.3.0 is the only py3.11 release; its FairChemModel targets
    # the v1 API the fork exposes -> batched eqv3 attempt.
    .pip_install("torch-sim-atomistic==0.3.0")
    # fairchem v1's OCPCalculator needs scipy.special.sph_harm (removed in 1.15+)
    .pip_install("scipy==1.14.1")
)

# ORB v3 — modern stack. torch-sim 0.6+ needs py3.12 and pins the MLIP
# compat matrix via extras (orb-models>=0.6.2; its fairchem extra wants
# fairchem-core>=2.19, i.e. the v2 API — incompatible with the PLaID-pinned
# fairchem 1.10 image above, which is why the stacks stay separate).
orb_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch-sim-atomistic[orb]==0.6.0", "pymatgen", "ase",
                 "huggingface_hub")
)

# Samsung GGNN EquFlashV2 ("equflashv2"): py3.12, torch 2.9.1 cu126,
# fairchem 1.10 no-deps, torch-sim 0.6 (README-tested pairing). GGNN's
# convolution picks conv_type flashtp > cueq > e3nn by availability; the
# fast path needs flashTP (public SNU-ARC release, ICML'25 — Samsung's
# .gitmodules just mirrors it internally), which compiles CUDA kernels at
# build time -> CUDA-devel base image for nvcc. CUDA_ARCH_LIST=80 = A100.
equflashv2_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12"
    )
    # clang: Modal's add_python interpreter was built with clang, so
    # setuptools links C extensions via clang++ — absent by default here.
    .apt_install("git", "clang")
    .run_commands(
        "git clone --depth 1 https://github.com/SamsungDS/GGNN.git /root/ggnn-repo",
        "pip install -r /root/ggnn-repo/requirements.txt",
        "pip install --no-deps -r /root/ggnn-repo/requirements-no-deps.txt",
        "pip install --no-deps -e /root/ggnn-repo",
        "git clone --depth 1 https://github.com/SNU-ARC/flashTP.git /root/flashTP",
        "pip install -r /root/flashTP/requirements.txt",
        "CUDA_ARCH_LIST=80 pip install /root/flashTP --no-build-isolation",
        'python -c "import flashTP_e3nn; print(\'flashTP OK\')"',
    )
    .pip_install("torch-sim-atomistic==0.6.0", "huggingface_hub")
)

# CHGNet + MACE: what matrl runs today.
baseline_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("chgnet>=0.3.0", "mace-torch>=0.3.0", "pymatgen", "ase")
)

# ------------------------------------------------------------ bench core ---


def _structures_from_payload(structures: list[dict]):
    """CIF payload -> [(name, ase.Atoms)]. Runs inside containers only."""
    import io

    from ase.io import read

    out = []
    for row in structures:
        try:
            atoms = read(io.StringIO(row["cif"]), format="cif")
            if len(atoms) > 1:
                out.append((row["name"], atoms))
        except Exception as e:  # noqa: BLE001 — benchmark must not die on one row
            print(f"skip {row['name']}: {e}")
    return out


def _bench_ase(name: str, calc, structures: list[dict], relax_steps: int,
               rattle: float = 0.05) -> dict:
    """Shared ASE-serial protocol: single-point each, then capped relax each.

    Relax copies are rattled (fixed seed) so every model does real
    optimization work — the raw validation CIFs are near-equilibrium and
    otherwise converge in 0 steps, which would time nothing.
    """
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE

    pairs = _structures_from_payload(structures)
    res: dict = {"model": name, "n_structures": len(pairs), "single": {}, "relax": {}}

    # Warmup (compile/caches) — not timed.
    warm = pairs[0][1].copy()
    warm.calc = calc
    warm.get_potential_energy()

    sp_times, sp_energies = [], {}
    for sname, atoms in pairs:
        a = atoms.copy()
        a.calc = calc
        t0 = time.perf_counter()
        try:
            e = a.get_potential_energy()
            sp_times.append(time.perf_counter() - t0)
            sp_energies[sname] = float(e) / len(a)
        except Exception as ex:  # noqa: BLE001
            sp_energies[sname] = None
            res.setdefault("errors", []).append(f"single {sname}: {ex}")

    rx_times, rx_steps, rx_energies = [], [], {}
    for sname, atoms in pairs:
        a = atoms.copy()
        if rattle > 0:
            a.rattle(stdev=rattle, seed=42)
        a.calc = calc
        t0 = time.perf_counter()
        try:
            dyn = FIRE(FrechetCellFilter(a), logfile=None)
            dyn.run(fmax=RELAX_FMAX, steps=relax_steps)
            rx_times.append(time.perf_counter() - t0)
            rx_steps.append(int(dyn.nsteps))
            rx_energies[sname] = float(a.get_potential_energy()) / len(a)
        except Exception as ex:  # noqa: BLE001
            rx_energies[sname] = None
            res.setdefault("errors", []).append(f"relax {sname}: {ex}")

    def stats(ts):
        if not ts:
            return None
        s = sorted(ts)
        return {
            "median_s": s[len(s) // 2],
            "mean_s": sum(s) / len(s),
            "total_s": sum(s),
            "n": len(s),
        }

    res["single"] = {"stats": stats(sp_times), "e_per_atom": sp_energies}
    res["relax"] = {
        "stats": stats(rx_times),
        "steps": rx_steps,
        "steps_per_s": (sum(rx_steps) / sum(rx_times)) if rx_times else None,
        "e_per_atom": rx_energies,
    }
    return res


def _bench_torchsim(model, structures: list[dict], relax_steps: int,
                    rattle: float = 0.05) -> dict:
    """Batched relax over all structures at once (throughput ceiling)."""
    import torch_sim as ts

    pairs = _structures_from_payload(structures)
    atoms_list = []
    for _, a in pairs:
        a = a.copy()
        if rattle > 0:
            a.rattle(stdev=rattle, seed=42)
        atoms_list.append(a)
    t0 = time.perf_counter()
    common = dict(
        system=atoms_list,
        model=model,
        convergence_fn=ts.generate_force_convergence_fn(RELAX_FMAX),
        autobatcher=True,
        max_steps=relax_steps,
    )
    if hasattr(ts, "frechet_cell_fire"):  # torch-sim <= 0.5 (PLaID-era API)
        final_state = ts.optimize(optimizer=ts.frechet_cell_fire, **common)
    else:  # torch-sim >= 0.6: registry optimizer + cell filter via init_kwargs
        from torch_sim.optimizers.cell_filters import CellFilter

        final_state = ts.optimize(
            optimizer=ts.Optimizer.fire,
            init_kwargs={"cell_filter": CellFilter.frechet},
            **common,
        )
    wall = time.perf_counter() - t0
    e_per_atom = {
        name: float(e) / len(atoms)
        for (name, _), e, atoms in zip(pairs, final_state.energy, final_state.to_atoms())
    }
    return {
        "wall_s": wall,
        "structures_per_s": len(atoms_list) / wall,
        "e_per_atom": e_per_atom,
    }


def _hf_download(repo: str, filename: str, token: str | None) -> str:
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
        dest = f"/root/.cache/huggingface/direct/{repo.replace('/', '__')}/{filename}"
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


# ----------------------------------------------------------------- arms ----


@app.function(image=fairchem1_image, gpu=GPU, timeout=TIMEOUT,
              volumes={HF_CACHE_MOUNT: hf_cache})
def bench_fairchem_v1(which: str, structures: list[dict], relax_steps: int,
                      hf_token: str | None, do_batched: bool,
                      rattle: float = 0.05) -> dict:
    """eqv2 or esen via fairchem-core 1.10 (OCPCalculator + FairChemModel)."""
    from fairchem.core.common.relaxation.ase_utils import OCPCalculator

    ckpt_file = {
        "eqv2": "eqV2_86M_omat_mp_salex.pt",
        "esen": "esen_30m_oam.pt",
    }[which]
    print(f"[{which}] hf_token present: {bool(hf_token)}")
    t0 = time.perf_counter()
    try:
        ckpt = _hf_download("fairchem/OMAT24", ckpt_file, hf_token)
    except Exception as ex:  # noqa: BLE001
        return {"model": which, "gpu": GPU,
                "fatal": [f"hf download {ckpt_file}: {type(ex).__name__}: {ex}"]}
    calc = OCPCalculator(checkpoint_path=ckpt, cpu=False)
    res = {"gpu": GPU, "load_s": time.perf_counter() - t0}
    res.update(_bench_ase(which, calc, structures, relax_steps, rattle=rattle))

    if do_batched:
        try:
            from torch_sim.models.fairchem import FairChemModel

            model = FairChemModel(model=ckpt, cpu=False, compute_stress=True)
            res["batched"] = _bench_torchsim(model, structures, relax_steps, rattle=rattle)
        except Exception as ex:  # noqa: BLE001
            res["batched"] = {"error": str(ex)[:300]}
    hf_cache.commit()
    return res


@app.function(image=eqv3_image, gpu=GPU, timeout=TIMEOUT,
              volumes={HF_CACHE_MOUNT: hf_cache})
def bench_eqv3(structures: list[dict], relax_steps: int,
               hf_token: str | None, checkpoint: str,
               rattle: float = 0.05) -> dict:
    """EquiformerV3 via the atomicarchitects fairchem fork.

    Tries the v1 OCPCalculator path first, then the v2 FAIRChemCalculator
    path — the fork's base commit sits between API generations.
    """
    t0 = time.perf_counter()
    ckpt = _hf_download("mirror-physics/equiformer_v3", f"checkpoint/{checkpoint}", hf_token)

    calc, load_path, errs = None, None, []
    try:
        from fairchem.core.common.relaxation.ase_utils import OCPCalculator

        calc = OCPCalculator(checkpoint_path=ckpt, cpu=False)
        load_path = "OCPCalculator (fairchem v1 API)"
    except Exception as ex:  # noqa: BLE001
        errs.append(f"OCPCalculator: {ex}")
    if calc is None:
        try:
            from fairchem.core import FAIRChemCalculator, pretrained_mlip

            unit = pretrained_mlip.load_predict_unit(ckpt, device="cuda")
            calc = FAIRChemCalculator(unit, task_name="omat")
            load_path = "FAIRChemCalculator (fairchem v2 API)"
        except Exception as ex:  # noqa: BLE001
            errs.append(f"FAIRChemCalculator: {ex}")
    if calc is None:
        return {"model": "eqv3", "gpu": GPU, "fatal": errs}

    res = {"gpu": GPU, "load_s": time.perf_counter() - t0,
           "load_path": load_path, "checkpoint": checkpoint}
    res.update(_bench_ase("eqv3", calc, structures, relax_steps, rattle=rattle))
    try:
        from torch_sim.models.fairchem import FairChemModel

        model = FairChemModel(model=ckpt, cpu=False, compute_stress=True)
        res["batched"] = _bench_torchsim(model, structures, relax_steps,
                                         rattle=rattle)
    except Exception as ex:  # noqa: BLE001
        res["batched"] = {"error": str(ex)[:300]}
    hf_cache.commit()
    return res


@app.function(image=orb_image, gpu=GPU, timeout=TIMEOUT,
              volumes={HF_CACHE_MOUNT: hf_cache})
def bench_orb(structures: list[dict], relax_steps: int,
              hf_token: str | None, do_batched: bool,
              rattle: float = 0.05) -> dict:
    """ORB v3 (conservative, inf neighbors, omat) via orb-models."""
    if hf_token:
        os.environ.setdefault("HF_TOKEN", hf_token)
    from orb_models.forcefield import pretrained

    try:  # orb-models >= 0.6 moved the calculator and returns (model, adapter)
        from orb_models.forcefield.inference.calculator import ORBCalculator
    except ModuleNotFoundError:
        from orb_models.forcefield.calculator import ORBCalculator

    t0 = time.perf_counter()
    loaded = pretrained.orb_v3_conservative_inf_omat(
        device="cuda", precision="float32-high"
    )
    if isinstance(loaded, tuple):
        orbff, adapter = loaded
        calc = ORBCalculator(orbff, atoms_adapter=adapter, device="cuda")
    else:
        orbff, adapter = loaded, None
        calc = ORBCalculator(orbff, device="cuda")
    res = {"gpu": GPU, "load_s": time.perf_counter() - t0}
    res.update(_bench_ase("orb", calc, structures, relax_steps, rattle=rattle))

    if do_batched:
        try:
            from torch_sim.models.orb import OrbModel

            model = None
            for kwargs in (
                {"model": orbff, "atoms_adapter": adapter, "device": "cuda"},
                {"model": orbff, "device": "cuda", "compute_stress": True},
                {"model": orbff, "device": "cuda"},
            ):
                if "atoms_adapter" in kwargs and adapter is None:
                    continue
                try:
                    model = OrbModel(**kwargs)
                    break
                except TypeError:
                    continue
            if model is None:
                raise TypeError("no OrbModel constructor signature matched")
            res["batched"] = _bench_torchsim(model, structures, relax_steps, rattle=rattle)
        except Exception as ex:  # noqa: BLE001
            res["batched"] = {"error": str(ex)[:300]}
    hf_cache.commit()
    return res




@app.function(image=equflashv2_image, gpu=GPU, timeout=TIMEOUT,
              volumes={HF_CACHE_MOUNT: hf_cache})
def bench_equflashv2(structures: list[dict], relax_steps: int,
                     do_batched: bool, rattle: float = 0.05) -> dict:
    """Samsung GGNN EquFlashV2-OAM via UCalculator + GgnnModel (torch-sim)."""
    import urllib.request

    url = os.environ.get("EQUFLASHV2_URL",
                         "https://api.figshare.com/v2/file/download/65435007")
    dest = "/root/.cache/huggingface/figshare/equflashv2-OAM.pt"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    t0 = time.perf_counter()
    if not (os.path.isfile(dest) and os.path.getsize(dest) > 1_000_000):
        print(f"downloading {url}")
        with urllib.request.urlopen(url) as r, open(dest + ".part", "wb") as f:
            while True:
                chunk = r.read(1 << 22)
                if not chunk:
                    break
                f.write(chunk)
        if os.path.getsize(dest + ".part") < 1_000_000:
            raise RuntimeError("figshare download too small — WAF challenge?")
        os.replace(dest + ".part", dest)
    from GGNN.common.calculator import UCalculator

    calc = UCalculator(checkpoint_path=dest, cpu=False)
    res = {"gpu": GPU, "load_s": time.perf_counter() - t0}
    res.update(_bench_ase("equflashv2", calc, structures, relax_steps, rattle=rattle))

    if do_batched:
        try:
            import torch

            from GGNN.common.torchsim_model import GgnnModel

            model = GgnnModel(model=dest, device=torch.device("cuda"),
                              dtype=torch.float32, compute_forces=True,
                              compute_stress=True)
            res["batched"] = _bench_torchsim(model, structures, relax_steps,
                                             rattle=rattle)
        except Exception as ex:  # noqa: BLE001
            res["batched"] = {"error": str(ex)[:300]}
    hf_cache.commit()
    return res


@app.function(image=baseline_image, gpu=GPU, timeout=TIMEOUT,
              volumes={HF_CACHE_MOUNT: hf_cache})
def bench_baseline(which: str, structures: list[dict], relax_steps: int,
                   rattle: float = 0.05) -> dict:
    """chgnet / mace — the potentials matrl uses today, same protocol."""
    t0 = time.perf_counter()
    if which == "chgnet":
        from chgnet.model.dynamics import CHGNetCalculator
        from chgnet.model.model import CHGNet

        calc = CHGNetCalculator(model=CHGNet.load(use_device="cuda"), use_device="cuda")
    else:
        from mace.calculators import mace_mp

        calc = mace_mp(model="medium", device="cuda", default_dtype="float32")
    res = {"gpu": GPU, "load_s": time.perf_counter() - t0}
    res.update(_bench_ase(which, calc, structures, relax_steps, rattle=rattle))
    hf_cache.commit()
    return res


# ------------------------------------------------------------ entrypoint ---


def _load_cifs(smoke: bool) -> list[dict]:
    root = Path(__file__).resolve().parent.parent
    files = sorted(glob.glob(str(root / "report-results/validation_r2/*.cif")))
    if not files:
        raise SystemExit("no CIFs found in report-results/validation_r2/")
    if smoke:
        files = files[:3]
    return [{"name": Path(f).stem, "cif": Path(f).read_text()} for f in files]


def _load_samples_csv(path: str, n: int, seed: int) -> tuple[list[dict], dict]:
    """Sample n rows from a PLaID-style results CSV (cif column).

    Returns (payload, reference) where reference maps sample name to the
    CSV's existing eSEN-relaxed energy / e_above_hull for cross-validation.
    """
    import csv
    import random

    csv.field_size_limit(10_000_000)  # cif cells are multi-KB quoted strings
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("cif") or "").strip()]
    rng = random.Random(seed)
    picks = rng.sample(range(len(rows)), min(n, len(rows)))
    payload, reference = [], {}
    for i in sorted(picks):
        name = f"row{i:05d}"
        payload.append({"name": name, "cif": rows[i]["cif"]})
        reference[name] = {
            "ref_relaxed_energy": rows[i].get("relaxed_energy"),
            "ref_e_above_hull": rows[i].get("e_above_hull"),
            "ref_model": rows[i].get("model_name"),
        }
    return payload, reference


def _local_hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    for p in (Path.home() / ".cache/huggingface/token",
              Path.home() / ".huggingface/token"):
        if p.is_file():
            return p.read_text().strip()
    return None


def _fmt(x, mult=1000.0, suffix="ms"):
    return f"{x * mult:8.1f} {suffix}" if isinstance(x, (int, float)) else "     n/a"


@app.local_entrypoint()
def main(
    models: str = "eqv2,esen,eqv3,orb,chgnet,mace",
    relax_steps: int = 50,
    smoke: bool = False,
    batched: bool = True,
    eqv3_checkpoint: str = "omat24-mptrj-salex_gradient.pt",
    samples_csv: str = None,
    n_samples: int = 100,
    seed: int = 0,
):
    reference = None
    if samples_csv:
        # Real RL-generated structures are already off-equilibrium: no rattle.
        structures, reference = _load_samples_csv(samples_csv, n_samples, seed)
        rattle = 0.0
    else:
        structures = _load_cifs(smoke)
        rattle = 0.05
    token = _local_hf_token()
    arms = [m.strip() for m in models.split(",") if m.strip()]
    print(f"Benchmarking {arms} on {GPU} | {len(structures)} structures | "
          f"relax cap {relax_steps} steps | HF token: {'yes' if token else 'NO'}")

    calls = {}
    for m in arms:
        if m in ("eqv2", "esen"):
            calls[m] = bench_fairchem_v1.spawn(m, structures, relax_steps, token, batched, rattle)
        elif m == "eqv3":
            calls[m] = bench_eqv3.spawn(structures, relax_steps, token, eqv3_checkpoint, rattle)
        elif m == "orb":
            calls[m] = bench_orb.spawn(structures, relax_steps, token, batched, rattle)
        elif m == "equflashv2":
            calls[m] = bench_equflashv2.spawn(structures, relax_steps, batched, rattle)
        elif m in ("chgnet", "mace"):
            calls[m] = bench_baseline.spawn(m, structures, relax_steps, rattle)
        else:
            print(f"unknown model {m!r}, skipping")

    results = {}
    for m, call in calls.items():
        try:
            results[m] = call.get()
            print(f"[{m}] done")
        except Exception as ex:  # noqa: BLE001
            results[m] = {"model": m, "fatal": [str(ex)[:500]]}
            print(f"[{m}] FAILED: {ex}")

    # ---- table ----
    hdr = (f"{'model':8} {'load':>10} {'single/med':>12} {'relax/med':>12} "
           f"{'steps/s':>9} {'batched str/s':>14}")
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for m, r in results.items():
        if r.get("fatal"):
            print(f"{m:8} FATAL: {r['fatal'][0][:90]}")
            continue
        sp = (r.get("single") or {}).get("stats") or {}
        rx = (r.get("relax") or {}).get("stats") or {}
        sps = (r.get("relax") or {}).get("steps_per_s")
        bt = (r.get("batched") or {}).get("structures_per_s")
        sps_s = f"{sps:9.1f}" if isinstance(sps, (int, float)) else f"{'n/a':>9}"
        bt_s = f"{bt:14.2f}" if isinstance(bt, (int, float)) else f"{'n/a':>14}"
        print(f"{m:8} {_fmt(r.get('load_s'), 1, 's'):>10} "
              f"{_fmt(sp.get('median_s')):>12} {_fmt(rx.get('median_s')):>12} "
              f"{sps_s} {bt_s}")
        for e in (r.get("errors") or [])[:3]:
            print(f"         ! {e[:100]}")

    out_dir = Path(__file__).resolve().parent.parent / "report-results/mlip_bench"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = time.strftime("%Y%m%d-%H%M%S")
    out = out_dir / f"bench_{GPU}_{tag}{'_smoke' if smoke else ''}.json"
    out.write_text(json.dumps(
        {"gpu": GPU, "relax_steps": relax_steps, "fmax": RELAX_FMAX,
         "n_structures": len(structures), "rattle": rattle,
         "samples_csv": samples_csv, "seed": seed,
         "reference": reference, "results": results}, indent=2))
    print(f"\nwrote {out}")
