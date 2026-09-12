"""evals/judge.py: judge_track bookkeeping with fake judges (no fleet needed)."""

from __future__ import annotations

import asyncio

from pymatgen.core import Lattice, Structure

from evals import judge as judge_mod
from evals.protocol import load_protocol
from evals.tracks import build_track

PROTO = load_protocol()


def _rocksalt(a: str, b: str, latt: float) -> Structure:
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(latt), [a, b], [[0, 0, 0], [0.5, 0.5, 0.5]])


class FakeEv:
    def __init__(self, failed: int = 0):
        self._failed = failed

    def timing_stats(self):
        return {"endpoints": {"relax": {"requests": 4, "failed_requests": self._failed}}}


class FakeJudge:
    """Returns canned e_above_hull per structure index; None -> failed relax."""

    def __init__(self, backend: str, e_hulls: list, failed: int = 0):
        self.backend = backend
        self._e = e_hulls
        self.ev = FakeEv(failed)

    async def relax_all(self, structs, steps, fmax):
        assert (steps, fmax) == (PROTO.relax.steps, PROTO.relax.fmax)
        out = []
        for s, e in zip(structs, self._e):
            if s is None:
                out.append(None)
            else:
                out.append({"structure": s, "e_above_hull": e,
                            "relax_info": {"final_fmax": 0.01 if e is not None else None, "nsteps": 50}})
        return out


def test_judge_track_counts_and_consensus(monkeypatch):
    nacl, kbr = _rocksalt("Na", "Cl", 5.6), _rocksalt("K", "Br", 6.6)
    structs = [nacl, kbr, nacl.copy(), None]   # index 2 duplicates index 0
    rows = [{"completion": [], "metrics": {"submit_calls": 1}} for _ in structs]
    monkeypatch.setattr(judge_mod, "structures_for", lambda rows, lineage, fb: list(structs))
    monkeypatch.setattr(judge_mod, "novelty_reference", lambda structs: [])  # everything novel

    ref = FakeJudge("equflashv2", [-0.05, 0.05, -0.05, None])
    a = FakeJudge("orb-mpa", [-0.01, 0.2, -0.01, None])
    b = FakeJudge("esen", [-0.01, 0.05, 0.3, None])
    track = build_track("id", "mt", PROTO)

    res = asyncio.run(judge_mod.judge_track(
        track, rows, ref, [a, b], PROTO, submit_fallback=False, band_gap_url=None, log=lambda *_: None,
    ))

    assert res["n"] == 4 and res["reconstructed"] == 3 and res["submit_rate"] == 1.0
    j = res["judges"]
    # ref: idx 0 and 2 stable at <=0 but duplicates -> unique fails for both -> SUN 0;
    # at <0.1 idx 1 also stable and unique -> SUN 1
    assert j["equflashv2"]["role"] == "reference"
    assert j["equflashv2"]["stable"]["stable"] == 2 and j["equflashv2"]["stable"]["SUN"] == 0
    assert j["equflashv2"]["metastable"]["stable"] == 3 and j["equflashv2"]["metastable"]["SUN"] == 1
    # orb-mpa: idx 0,2 stable (dupes) -> SUN 0 at both thresholds
    assert j["orb-mpa"]["stable"]["SUN"] == 0 and j["orb-mpa"]["metastable"]["SUN"] == 0
    # esen: idx 0 is stable but uniqueness is judged against the WHOLE batch
    # (PLaID semantics), so its unstable duplicate idx 2 still disqualifies
    # it -> SUN 0 at <=0; at <0.1 idx 1 (KBr) is stable, unique, novel -> 1
    assert j["esen"]["stable"]["SUN"] == 0 and j["esen"]["metastable"]["SUN"] == 1
    assert j["esen"]["stable"]["stable"] == 1 and j["esen"]["stable"]["unique"] == 0
    assert j["esen"]["metastable"]["sun_flags"] == "010-"
    assert j["esen"]["relax"] == {"relaxed": 3, "with_final_fmax": 3, "converged": 3, "hit_step_cap": 0,
                                  "converged_frac": 1.0, "nsteps_p50": 50, "nsteps_max": 50}
    c = res["consensus"]
    assert c["judges"] == ["orb-mpa", "esen"]
    assert c["stable"] == {"SUN_unanimous": 0, "SUN_majority": 0, "SUN_any": 0}
    assert c["metastable"] == {"SUN_unanimous": 0, "SUN_majority": 0, "SUN_any": 1}
    assert "property" not in c and "property" not in j["esen"]
    assert "suppressed" not in j["esen"]


def test_judge_track_suppresses_a_broken_pass(monkeypatch):
    nacl = _rocksalt("Na", "Cl", 5.6)
    monkeypatch.setattr(judge_mod, "structures_for", lambda rows, lineage, fb: [nacl])
    monkeypatch.setattr(judge_mod, "novelty_reference", lambda structs: [])
    rows = [{"completion": []}]
    ref = FakeJudge("equflashv2", [0.0])
    bad = FakeJudge("orb-mpa", [None], failed=4)
    ok = FakeJudge("esen", [0.0])
    res = asyncio.run(judge_mod.judge_track(
        build_track("uncond", "st", PROTO), rows, ref, [bad, ok], PROTO,
        submit_fallback=False, band_gap_url=None, log=lambda *_: None,
    ))
    assert "suppressed" in res["judges"]["orb-mpa"]
    assert res["submit_rate"] is None  # single-turn


def test_judge_track_exports_structures(monkeypatch, tmp_path):
    import csv
    import json

    nacl, kbr = _rocksalt("Na", "Cl", 5.6), _rocksalt("K", "Br", 6.6)
    structs = [nacl, None, kbr]
    rows = [{"completion": [], "example_id": k} for k in (7, 8, 9)]
    monkeypatch.setattr(judge_mod, "structures_for", lambda rows, lineage, fb: list(structs))
    monkeypatch.setattr(judge_mod, "novelty_reference", lambda structs: [])
    ref = FakeJudge("equflashv2", [-0.05, None, 0.05])
    orb = FakeJudge("orb-mpa", [0.0, None, None])
    esen = FakeJudge("esen", [0.2, None, 0.05])
    track = build_track("uncond", "mt", PROTO)

    out = tmp_path / "structures"
    asyncio.run(judge_mod.judge_track(
        track, rows, ref, [orb, esen], PROTO, submit_fallback=False,
        band_gap_url=None, log=lambda *_: None, export_dir=out,
    ))
    assert sorted(p.name for p in out.iterdir()) == [
        "mt_uncond_generated.csv", "mt_uncond_relaxed_equflashv2.csv",
        "mt_uncond_relaxed_esen.csv", "mt_uncond_relaxed_orb-mpa.csv",
    ]
    gen = list(csv.DictReader(open(out / "mt_uncond_generated.csv")))
    # the rollout without a structure is omitted, positions preserved
    assert [r["rollout_index"] for r in gen] == ["0", "2"]
    assert [r["example_id"] for r in gen] == ["7", "9"]
    assert Structure.from_dict(json.loads(gen[1]["structure"])).composition.reduced_formula == "KBr"
    relaxed = list(csv.DictReader(open(out / "mt_uncond_relaxed_orb-mpa.csv")))
    assert [r["relax_ok"] for r in relaxed] == ["True", "False"]
    assert [r["converged"] for r in relaxed] == ["True", "False"]
    assert relaxed[0]["e_above_hull_ev_per_atom"] == "0.0"

    # fallback (diagnostic) passes never export
    fb = tmp_path / "fb"
    asyncio.run(judge_mod.judge_track(
        track, rows, ref, [orb, esen], PROTO, submit_fallback=True,
        band_gap_url=None, log=lambda *_: None, export_dir=fb,
    ))
    assert not fb.exists()

    # export_n: an exact-size subset, same rollout set in every file
    lim = tmp_path / "lim"
    asyncio.run(judge_mod.judge_track(
        track, rows, ref, [orb, esen], PROTO, submit_fallback=False,
        band_gap_url=None, log=lambda *_: None, export_dir=lim, export_n=1,
    ))
    sub = lim / "genbench_n1"
    assert sorted(p.name for p in sub.iterdir()) == sorted(
        p.name for p in lim.iterdir() if p.is_file()
    )
    for f in sub.iterdir():
        assert [r["rollout_index"] for r in csv.DictReader(open(f))] == ["0"]
    assert len(list(csv.DictReader(open(lim / "mt_uncond_generated.csv")))) == 2
