"""Tests for the unconditional prompt mode and the eval-plan metric additions
(structural novelty split, constraint satisfaction).
See plans/matrl_eval_conditioning_plan.md §5, §3."""

from __future__ import annotations

import json
import random

from pymatgen.core import Lattice, Structure

from matrl.data.targets import (
    UNCONDITIONAL_TEMPLATE,
    build_unconditional_eval_set,
    make_row,
)
from matrl.metrics.sun import (
    StructureRecord,
    compute_sun_metrics,
    constraint_satisfied,
)


def _rocksalt(species, a=5.0) -> Structure:
    return Structure.from_spacegroup(
        225, Lattice.cubic(a), species, [[0, 0, 0], [0.5, 0, 0]]
    )


# ---------------------------------------------------------------- targets ---


def test_make_row_unconditional():
    s = _rocksalt(["Na", "Cl"], 5.64)
    row = make_row(s, mode="unconditional", split_source="mp20_train")
    assert row is not None
    assert row["prompt"] == [{"role": "user", "content": UNCONDITIONAL_TEMPLATE}]
    assert row["answer"] == ""
    info = json.loads(row["info"])
    assert info["target_type"] == "unconditional"
    # No constraint leaks into the row: composition of the source structure
    # must not appear anywhere in prompt or info.
    assert "elements" not in info and "formula" not in info
    assert "Na" not in row["prompt"][0]["content"]


def test_mode_draw_backward_compatible():
    """With unconditional_frac=0 the mode sequence must equal the legacy
    ``'formula' if rng.random() < frac else 'element_set'`` sequence."""
    ff = 0.2
    legacy = [
        "formula" if random.Random(0).random() < ff else "element_set"
        for _ in range(1)
    ]
    rng_old, rng_new = random.Random(7), random.Random(7)
    for _ in range(500):
        old = "formula" if rng_old.random() < ff else "element_set"
        r = rng_new.random()
        if r < ff:
            new = "formula"
        elif r < ff + 0.0:
            new = "unconditional"
        else:
            new = "element_set"
        assert new == old
    assert legacy  # silence unused-var lint


def test_mode_fractions_roughly_respected():
    ff, uf = 0.2, 0.2
    rng = random.Random(3)
    counts = {"formula": 0, "unconditional": 0, "element_set": 0}
    n = 5000
    for _ in range(n):
        r = rng.random()
        mode = "formula" if r < ff else ("unconditional" if r < ff + uf else "element_set")
        counts[mode] += 1
    assert abs(counts["formula"] / n - 0.2) < 0.03
    assert abs(counts["unconditional"] / n - 0.2) < 0.03
    assert abs(counts["element_set"] / n - 0.6) < 0.03


def test_build_unconditional_eval_set():
    ds = build_unconditional_eval_set(n=7, seed=1)
    assert len(ds) == 7
    infos = {row["info"] for row in ds}
    assert len(infos) == 1  # identical rows by design
    assert json.loads(next(iter(infos)))["target_type"] == "unconditional"


# ---------------------------------------------------- constraint satisfied ---


def test_constraint_element_set():
    s = _rocksalt(["Na", "Cl"], 5.64)
    info = {"target_type": "element_set", "elements": ["Cl", "Na"]}
    cs = constraint_satisfied(s, info)
    assert cs == {"satisfied": True, "exact": True}

    # Missing prompted element -> not satisfied.
    cs = constraint_satisfied(s, {"target_type": "element_set", "elements": ["Na", "K"]})
    assert cs == {"satisfied": False, "exact": False}

    # Prompted subset present but extra element smuggled in: literal reading
    # satisfied, exact reading not.
    cs = constraint_satisfied(s, {"target_type": "element_set", "elements": ["Na"]})
    assert cs == {"satisfied": True, "exact": False}


def test_constraint_formula_and_unconditional():
    s = _rocksalt(["Na", "Cl"], 5.64)
    assert constraint_satisfied(s, {"target_type": "formula", "formula": "NaCl"}) == {
        "satisfied": True,
        "exact": True,
    }
    assert constraint_satisfied(s, {"target_type": "formula", "formula": "KBr"}) == {
        "satisfied": False,
        "exact": False,
    }
    assert constraint_satisfied(s, {"target_type": "unconditional"}) is None
    assert constraint_satisfied(None, {"target_type": "formula", "formula": "NaCl"}) is None


# ---------------------------------------------------- structural novelty ---


def test_novelty_split_element_swap_is_not_new_prototype():
    """KBr rocksalt vs a NaCl-rocksalt reference: compositionally novel
    (default matcher can't map species) but the SAME prototype under the
    species-blind pass -> novel yes, novel_prototype no."""
    gen = _rocksalt(["K", "Br"], 6.6)
    ref = _rocksalt(["Na", "Cl"], 5.64)
    m = compute_sun_metrics(
        [StructureRecord(gen, e_above_hull=0.0)],
        train_structures=[ref],
        structural_novelty=True,
    )
    assert m.n_novel == 1
    assert m.n_novel_prototype == 0
    assert m.per_structure[0]["novel"] is True
    assert m.per_structure[0]["novel_prototype"] is False


def test_novelty_split_new_prototype_counted():
    """No reference at all: a novel structure is also prototype-novel."""
    gen = _rocksalt(["K", "Br"], 6.6)
    m = compute_sun_metrics(
        [StructureRecord(gen, e_above_hull=0.0)],
        train_structures=[],
        structural_novelty=True,
    )
    assert m.n_novel == 1
    assert m.n_novel_prototype == 1


def test_duplicated_motif_counts_once_not_zero():
    """A stable motif generated three times is ONE S.U.N. class (PLaID++ /
    MatterGen / LeMat); an unstable copy must not cancel the stable one."""
    gen = _rocksalt(["K", "Br"], 6.6)
    other = _rocksalt(["Na", "Cl"], 5.64)
    recs = [
        StructureRecord(gen.copy(), e_above_hull=0.3),   # unstable copy first
        StructureRecord(gen.copy(), e_above_hull=0.0),
        StructureRecord(gen.copy(), e_above_hull=-0.01),
        StructureRecord(other, e_above_hull=0.0),
    ]
    m = compute_sun_metrics(recs, train_structures=[])
    assert m.n_stable == 3
    assert m.n_unique == 2
    assert m.n_sun == 2
    assert [p["sun"] for p in m.per_structure] == [False, True, False, True]


def test_novelty_split_off_by_default():
    gen = _rocksalt(["K", "Br"], 6.6)
    m = compute_sun_metrics(
        [StructureRecord(gen, e_above_hull=0.0)], train_structures=[]
    )
    assert m.n_novel_prototype == -1
    assert m.per_structure[0]["novel_prototype"] is None


# ------------------------------------------------------- constraint gate ---


def test_constraint_factor_gates_off_prompt_chemistry():
    from matrl.rubrics.stability import CONSTRAINT_VIOLATION_FACTOR, _constraint_factor

    s = _rocksalt(["Na", "Cl"], 5.64)
    # honored element_set -> 1.0
    st = {"structure": s, "info": {"target_type": "element_set", "elements": ["Na", "Cl"]}}
    assert _constraint_factor(st) == 1.0
    assert st["constraint_factor"] == 1.0
    # prompted element missing -> gated
    st = {"structure": s, "info": {"target_type": "element_set", "elements": ["K", "Cl"]}}
    assert _constraint_factor(st) == CONSTRAINT_VIOLATION_FACTOR
    # unconditional -> no gate; json-string info handled
    st = {"structure": s, "info": json.dumps({"target_type": "unconditional"})}
    assert _constraint_factor(st) == 1.0
    # missing structure/info -> no gate
    assert _constraint_factor({"structure": None, "info": {}}) == 1.0


# ------------------------------------------------------ round-2 reward ---


def test_repetition_memory_cross_call():
    from matrl.rubrics.stability import RepetitionMemory

    m = RepetitionMemory(size=3)
    # first sighting: not seen; None never tracked
    assert m.check_and_add([("NaCl", 225), None, ("KBr", 225)]) == [False, False, False]
    # second call: both known keys flagged
    assert m.check_and_add([("NaCl", 225), ("KBr", 225), ("CsI", 221)]) == [True, True, False]
    # ring eviction: size 3, oldest (NaCl) evicted after CsI+2 more inserts
    m.check_and_add([("A", 1), ("B", 2)])
    assert m.check_and_add([("NaCl", 225)]) == [False]  # evicted -> fresh again


def test_constraint_gate_hard_zero():
    from matrl.rubrics.stability import CONSTRAINT_VIOLATION_FACTOR, _constraint_factor

    assert CONSTRAINT_VIOLATION_FACTOR == 0.0
    s = _rocksalt(["Na", "Cl"], 5.64)
    st = {"structure": s, "info": {"target_type": "element_set", "elements": ["K", "Cl"]}}
    assert _constraint_factor(st) == 0.0


def test_constraint_gate_zeros_both_sun_bonuses():
    """A zero constraint factor must not be replaced by the default scale."""
    import asyncio

    from matrl.rubrics.stability import (
        sun_conjunction_bonus,
        sun_group_marginal_bonus,
    )

    state = {
        "valid": True,
        "structure": _rocksalt(["Na", "Cl"], 5.64),
        "info": {
            "target_type": "element_set",
            "elements": ["K", "Cl"],
        },
        "chgnet": {"e_above_hull": 0.0},
        "novelty": {"max_sim": 0.0, "nearest": None},
        "composition_known_factor": 1.0,
        "repetition_hit": False,
    }

    assert asyncio.run(sun_conjunction_bonus([state])) == [0.0]
    assert asyncio.run(sun_group_marginal_bonus([state])) == [0.0]


def test_repetition_memory_wired_into_honest_reward():
    """Integration: same structure scored in two separate rubric calls gets
    the duplicate gate + loses SUN bonus on the second call."""
    import asyncio
    import matrl.rubrics.stability as stab

    class FakeChgnet:
        async def relax_score(self, structure, steps=500, fmax=0.02):
            return {"formation_energy": -1.0, "e_above_hull": 0.0, "valid": True,
                    "relaxed_structure": structure}

    s = _rocksalt(["Na", "Cl"], 5.64)
    def mk_state():
        return {"valid": True, "structure": s.copy(),
                "novelty": {"max_sim": 0.0, "nearest": None},
                "info": {"target_type": "unconditional"}}

    old_mem = stab._rep_memory
    stab._rep_memory = stab.RepetitionMemory(size=100)
    try:
        import os
        os.environ["MATRL_COMPOSITION_NOVELTY"] = "0"  # isolate: no MP calls
        st1, st2 = mk_state(), mk_state()
        r1 = asyncio.run(stab.stability_reward_honest([st1], chgnet=FakeChgnet()))
        r2 = asyncio.run(stab.stability_reward_honest([st2], chgnet=FakeChgnet()))
        assert r1[0] > 0.9, f"first sighting should score ~1.0, got {r1}"
        assert abs(r2[0] - r1[0] * stab.HONEST_UNIQ_DUP_FACTOR) < 1e-6, \
            f"second call should be gated: {r2} vs {r1}"
        assert st2["repetition_hit"] is True
        b2 = asyncio.run(stab.sun_conjunction_bonus([st2]))
        assert b2[0] == 0.0, "repeated structure must not earn SUN bonus"
        b1 = asyncio.run(stab.sun_conjunction_bonus([st1]))
        assert b1[0] > 0.0, "fresh SUN structure should earn bonus"
    finally:
        stab._rep_memory = old_mem
        os.environ.pop("MATRL_COMPOSITION_NOVELTY", None)


def test_constraint_gate_exact_round3():
    """Round 3: the extra-elements exploit (prompted ⊆ generated but != ) is gated."""
    from matrl.rubrics.stability import _constraint_factor

    s = _rocksalt(["Na", "Cl"], 5.64)
    # exploit case: prompt asked for Na only; structure adds Cl -> literal pass, exact fail
    st = {"structure": s, "info": {"target_type": "element_set", "elements": ["Na"]}}
    assert _constraint_factor(st) == 0.0
    # exact match still passes
    st = {"structure": s, "info": {"target_type": "element_set", "elements": ["Cl", "Na"]}}
    assert _constraint_factor(st) == 1.0
