#!/usr/bin/env python3
"""Stress one MLIP server like a burst of independent RL reward workers.

The stock autobatcher benchmark sends one request at a time using relaxed
PLaID structures. This harness instead creates several independent
RemoteMLIPEvaluator clients, gives each a few hundred deterministically
strained/displaced structures, and overlaps their requests. With a server
queue capacity of 512 and four 256-structure workers, at least one request
must receive backpressure and be replayed by its owning client.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import math
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from pymatgen.core import Element, Lattice, Structure

from matrl.evaluators.remote_mlip import RemoteMLIPEvaluator

EQUFLASHV2_SUPPORTED_ATOMIC_NUMBERS = (
    frozenset(range(1, 84)) | frozenset(range(89, 95))
)


class _SyntheticHull:
    """Keep this transport/queue test independent of the MP hull artifact."""

    def score(self, structure: Structure, energy: float) -> tuple[float, float]:
        return float(energy) / len(structure), 0.05


def _get_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310
        return json.load(response)


def _minimum_distance(structure: Structure) -> float:
    distances = np.asarray(structure.distance_matrix, dtype=float)
    np.fill_diagonal(distances, np.inf)
    return float(distances.min())


def _perturb(
    structure: Structure, seed: int
) -> tuple[Structure, dict[str, float]]:
    """Apply moderate cell strain plus per-site Cartesian displacement."""

    rng = np.random.default_rng(seed)
    diagonal = rng.uniform(-0.06, 0.06, size=3)
    shear = rng.uniform(-0.015, 0.015, size=(3, 3))
    shear = np.triu(shear, 1)
    transform = np.eye(3) + np.diag(diagonal) + shear + shear.T
    lattice = Lattice(transform @ np.asarray(structure.lattice.matrix))

    sigma = float(rng.uniform(0.08, 0.16))
    displacements = rng.normal(0.0, sigma, size=(len(structure), 3))
    displacements -= displacements.mean(axis=0, keepdims=True)
    strained = Structure(
        lattice,
        structure.species,
        structure.frac_coords,
        coords_are_cartesian=False,
        to_unit_cell=True,
    )
    perturbed = Structure(
        lattice,
        strained.species,
        strained.cart_coords + displacements,
        coords_are_cartesian=True,
        to_unit_cell=True,
    )
    rms_displacement = float(np.sqrt(np.mean(np.sum(displacements**2, axis=1))))
    return perturbed, {
        "max_abs_axis_strain": float(np.max(np.abs(diagonal))),
        "rms_displacement_a": rms_displacement,
    }


def _load_structures(
    csv_path: Path, count: int, seed: int
) -> tuple[list[Structure], dict[str, Any]]:
    csv.field_size_limit(sys.maxsize)
    selected: list[Structure] = []
    material_ids: list[str] = []
    strains: list[float] = []
    displacements: list[float] = []
    skipped = Counter()

    with csv_path.open(newline="") as handle:
        for row_number, row in enumerate(csv.DictReader(handle), start=2):
            cif = (row.get("cif") or "").strip()
            if not cif:
                skipped["missing_cif"] += 1
                continue
            try:
                source = Structure.from_str(cif, fmt="cif")
            except Exception:
                skipped["parse"] += 1
                continue
            atomic_numbers = {int(element.Z) for site in source for element in site.species}
            if (
                not atomic_numbers
                or not atomic_numbers <= EQUFLASHV2_SUPPORTED_ATOMIC_NUMBERS
            ):
                skipped["unsupported_element"] += 1
                continue
            if not 2 <= len(source) <= 96:
                skipped["atom_count"] += 1
                continue
            volume_per_atom = float(source.volume / len(source))
            if not 3.0 <= volume_per_atom <= 150.0:
                skipped["source_volume"] += 1
                continue
            try:
                candidate, metrics = _perturb(source, seed + row_number * 1009)
                if candidate.volume <= 0 or not math.isfinite(candidate.volume):
                    raise ValueError("non-finite volume")
                if _minimum_distance(candidate) < 0.65:
                    skipped["post_perturb_overlap"] += 1
                    continue
            except Exception:
                skipped["perturb"] += 1
                continue
            selected.append(candidate)
            material_ids.append(str(row.get("material_id") or row_number))
            strains.append(metrics["max_abs_axis_strain"])
            displacements.append(metrics["rms_displacement_a"])
            if len(selected) == count:
                break

    if len(selected) != count:
        raise RuntimeError(
            f"needed {count} eligible structures, found {len(selected)} in {csv_path}"
        )
    metadata = {
        "structures": len(selected),
        "unique_material_ids": len(set(material_ids)),
        "first_material_id": material_ids[0],
        "last_material_id": material_ids[-1],
        "mean_max_abs_axis_strain": float(np.mean(strains)),
        "mean_rms_displacement_a": float(np.mean(displacements)),
        "skipped": dict(skipped),
    }
    return selected, metadata


def _load_incident_batch(archive: Path, member: str) -> tuple[list[Structure], dict[str, Any]]:
    """Load an exact retained CUDA-poisoning payload from the r4 archive."""

    with zipfile.ZipFile(archive) as handle:
        payload = json.loads(handle.read(member))
    cifs = payload.get("cifs") or []
    structures = [Structure.from_str(cif, fmt="cif") for cif in cifs]
    return structures, {
        "archive": str(archive),
        "member": member,
        "structures": len(structures),
        "captured_steps": payload.get("steps"),
        "captured_fmax": payload.get("fmax"),
        "captured_t": payload.get("t"),
    }


async def _run(args: argparse.Namespace) -> dict[str, Any]:
    total = args.workers * args.per_worker
    structures, dataset = _load_structures(args.csv, total, args.seed)
    if args.incident_zip:
        incident, incident_metadata = _load_incident_batch(
            args.incident_zip, args.incident_member
        )
        if len(incident) > total:
            raise RuntimeError(
                f"incident batch has {len(incident)} structures, test only has {total}"
            )
        structures[: len(incident)] = incident
        dataset["incident"] = incident_metadata
        if args.inject_unsupported_z is not None:
            target = args.inject_incident_index
            if not 0 <= target < len(incident):
                raise RuntimeError(
                    f"incident injection index {target} is outside {len(incident)} structures"
                )
            injected = structures[target].copy()
            original_z = int(injected[0].specie.Z)
            injected.replace(0, Element.from_Z(args.inject_unsupported_z))
            structures[target] = injected
            dataset["incident"]["injection"] = {
                "structure_index": target,
                "site_index": 0,
                "original_z": original_z,
                "injected_z": args.inject_unsupported_z,
            }
    logging.info("DATASET=%s", json.dumps(dataset, sort_keys=True))

    evaluators = [
        RemoteMLIPEvaluator(
            score_url=f"{args.base_url}/score",
            relax_url=f"{args.base_url}/relax",
            hull_cache=_SyntheticHull(),
            timeout_s=args.timeout,
            relax_max_batch=(
                args.relax_max_batch
                if args.relax_max_batch is not None
                else args.per_worker
            ),
            expect_backend="equflashv2",
        )
        for _ in range(args.workers)
    ]
    try:
        served = evaluators[0].check_backend(
            timeout_s=30.0, readiness_timeout_s=args.readiness_timeout
        )
    except TypeError:
        # Pre-PR main has no bounded readiness window on check_backend.
        served = evaluators[0].check_backend(timeout_s=30.0)
    if served != "equflashv2":
        raise RuntimeError(f"expected equflashv2, got {served}")

    async def worker(
        worker_index: int,
        batch_override: list[Structure] | None = None,
    ) -> list[dict[str, Any]]:
        if batch_override is not None:
            batch = batch_override
        elif args.round_robin:
            batch = structures[worker_index::args.workers]
        else:
            start = worker_index * args.per_worker
            batch = structures[start : start + args.per_worker]
        started = time.monotonic()
        results = await asyncio.gather(
            *(
                evaluators[worker_index].relax_score(
                    structure, steps=args.steps, fmax=args.fmax
                )
                for structure in batch
            )
        )
        logging.info(
            "WORKER=%s",
            json.dumps(
                {
                    "worker": worker_index,
                    "structures": len(results),
                    "valid": sum(bool(result.get("valid")) for result in results),
                    "elapsed_s": round(time.monotonic() - started, 3),
                    "timing": evaluators[worker_index].timing_stats(),
                },
                sort_keys=True,
            ),
        )
        return results

    started = time.monotonic()
    primer_result: dict[str, Any] | None = None
    incident_dispatcher_after: dict[str, Any] | None = None
    if args.prime_incident_batch:
        incident_count = int(dataset["incident"]["structures"])
        if incident_count != args.workers * 4:
            raise RuntimeError(
                "primed incident replay requires exactly four incident calls per worker; "
                f"got {incident_count} structures across {args.workers} workers"
            )
        primer = RemoteMLIPEvaluator(
            score_url=f"{args.base_url}/score",
            relax_url=f"{args.base_url}/relax",
            hull_cache=_SyntheticHull(),
            timeout_s=args.timeout,
            relax_max_batch=1,
            expect_backend="equflashv2",
        )
        primer_task = asyncio.create_task(
            primer.relax_score(
                structures[incident_count], steps=args.steps, fmax=args.fmax
            )
        )
        await asyncio.sleep(args.incident_gather_delay)
        incident_tasks = [
            asyncio.create_task(
                evaluators[index % args.workers].relax_score(
                    structure, steps=args.steps, fmax=args.fmax
                )
            )
            for index, structure in enumerate(structures[:incident_count])
        ]
        primer_result = await primer_task
        incident_results = await asyncio.gather(*incident_tasks)
        await primer.aclose()
        incident_stats = await asyncio.to_thread(
            _get_json, f"{args.base_url}/stats"
        )
        incident_dispatcher_after = incident_stats.get("relax_dispatcher") or {}
        logging.info(
            "INCIDENT_BATCH=%s",
            json.dumps(
                {
                    "structures": incident_count,
                    "valid": sum(
                        bool(result.get("valid")) for result in incident_results
                    ),
                    "primer_valid": bool(primer_result.get("valid")),
                    "dispatcher": incident_dispatcher_after,
                },
                sort_keys=True,
            ),
        )
        remaining = structures[incident_count:]
        filler_results = await asyncio.gather(*(
            asyncio.create_task(worker(worker_index, remaining[worker_index::args.workers]))
            for worker_index in range(args.workers)
        ))
        worker_results = [incident_results, *filler_results]
    elif args.worker_stagger is not None:
        async def staggered_worker(worker_index: int) -> list[dict[str, Any]]:
            await asyncio.sleep(worker_index * args.worker_stagger)
            return await worker(worker_index)

        worker_results = await asyncio.gather(*(
            asyncio.create_task(staggered_worker(worker_index))
            for worker_index in range(args.workers)
        ))
    else:
        # Backpressure mode: put one work list on the GPU, then overflow the
        # bounded server queue with the remaining independent clients.
        first = asyncio.create_task(worker(0))
        await asyncio.sleep(args.followers_delay)
        followers = [
            asyncio.create_task(worker(worker_index))
            for worker_index in range(1, args.workers)
        ]
        worker_results = [await first, *(await asyncio.gather(*followers))]
    elapsed = time.monotonic() - started

    flat = [result for results in worker_results for result in results]
    failure_codes = Counter(
        str(result.get("error_code"))
        for result in flat
        if not result.get("valid")
    )

    # A checkpoint-unsupported element is rejected before it can reach CUDA.
    polonium = Structure(Lattice.cubic(4.0), ["Po"], [[0.0, 0.0, 0.0]])
    negative = await evaluators[0].relax_score(
        polonium, steps=args.steps, fmax=args.fmax
    )

    # A post-stress canary proves that the same warm CUDA context still works.
    sentinel = Structure(
        Lattice.cubic(5.64), ["Na", "Cl"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]
    )
    sentinel_result = await evaluators[0].relax_score(
        sentinel, steps=args.steps, fmax=args.fmax
    )

    for evaluator in evaluators:
        await evaluator.aclose()

    health = await asyncio.to_thread(_get_json, f"{args.base_url}/health")
    stats = await asyncio.to_thread(_get_json, f"{args.base_url}/stats")
    dispatcher = stats.get("relax_dispatcher") or {}
    summary = {
        "dataset": dataset,
        "requested": total,
        "valid": sum(bool(result.get("valid")) for result in flat),
        "invalid": sum(not bool(result.get("valid")) for result in flat),
        "failure_codes": dict(failure_codes),
        "elapsed_s": round(elapsed, 3),
        "structures_per_s": round(total / elapsed, 3),
        "negative_control": {
            key: negative.get(key)
            for key in ("valid", "failure_kind", "error_code", "error")
            if key in negative
        },
        "post_stress_sentinel_valid": bool(sentinel_result.get("valid")),
        "gather_primer_valid": (
            bool(primer_result.get("valid")) if primer_result is not None else None
        ),
        "incident_dispatcher_after": incident_dispatcher_after,
        "health": health,
        "dispatcher": dispatcher,
        "server_stats": stats,
        "worker_timing": [evaluator.timing_stats() for evaluator in evaluators],
    }

    failures = []
    expected_valid = total - args.expected_invalid
    if summary["valid"] != expected_valid:
        failures.append(
            f"expected {expected_valid}/{total} valid stress structures, "
            f"observed {summary['valid']}/{total}"
        )
    if (
        not args.comparison_mode
        and negative.get("error_code") != "unsupported_element"
    ):
        failures.append(f"polonium negative control was not rejected safely: {negative}")
    if not sentinel_result.get("valid"):
        failures.append(f"post-stress sentinel failed: {sentinel_result}")
    if primer_result is not None and not primer_result.get("valid"):
        failures.append(f"gather primer failed: {primer_result}")
    if incident_dispatcher_after is not None and int(
        incident_dispatcher_after.get("last_batch_structures") or 0
    ) != int(dataset["incident"]["structures"]):
        failures.append(
            "retained incident payload was not executed as one exact physical batch: "
            f"{incident_dispatcher_after}"
        )
    if health.get("ready") is not True or health.get("backend") != "equflashv2":
        failures.append(f"server unhealthy after stress: {health}")
    if (
        not args.comparison_mode
        and int(dispatcher.get("rejected_requests") or 0) < 1
    ):
        failures.append(f"backpressure was not exercised: {dispatcher}")
    if int(dispatcher.get("max_requests_per_batch") or 0) < 2:
        failures.append(f"server did not coalesce independent clients: {dispatcher}")
    if int(dispatcher.get("pending_requests") or 0) != 0:
        failures.append(f"pending requests remain after completion: {dispatcher}")
    summary["assertions"] = {"passed": not failures, "failures": failures}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("FINAL_SUMMARY=" + json.dumps(summary, sort_keys=True), flush=True)
    if failures:
        raise RuntimeError("; ".join(failures))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8300")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--per-worker", type=int, default=256)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--fmax", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--followers-delay", type=float, default=1.0)
    parser.add_argument(
        "--worker-stagger",
        type=float,
        help="start worker i after i*seconds; enables rolling-stream mode",
    )
    parser.add_argument(
        "--relax-max-batch",
        type=int,
        help="client HTTP work-list size (use 1 to match the r4 judge incident)",
    )
    parser.add_argument(
        "--round-robin",
        action="store_true",
        help="distribute consecutive inputs across workers instead of contiguous chunks",
    )
    parser.add_argument("--expected-invalid", type=int, default=0)
    parser.add_argument("--incident-zip", type=Path)
    parser.add_argument(
        "--prime-incident-batch",
        action="store_true",
        help="queue the retained incident payload behind one active relaxation",
    )
    parser.add_argument("--incident-gather-delay", type=float, default=2.0)
    parser.add_argument(
        "--incident-member",
        default="infra/pending/3222655.json",
    )
    parser.add_argument("--inject-unsupported-z", type=int)
    parser.add_argument("--inject-incident-index", type=int, default=29)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--readiness-timeout", type=float, default=360.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--comparison-mode",
        action="store_true",
        help=(
            "require end-to-end success but do not require PR-only "
            "backpressure/structured-invalid fields"
        ),
    )
    args = parser.parse_args()
    if args.workers < 4 or args.per_worker < 1:
        parser.error("this backpressure scenario requires at least four workers")
    if args.expected_invalid < 0 or args.expected_invalid > args.workers * args.per_worker:
        parser.error("--expected-invalid is outside the test population")
    if args.prime_incident_batch and not args.incident_zip:
        parser.error("--prime-incident-batch requires --incident-zip")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
