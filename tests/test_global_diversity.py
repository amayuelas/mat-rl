"""Round-10 run-wide marginal diversity.

The point of this term is that it works ACROSS env-worker PROCESSES —
``num_workers = 8`` is what fragmented ``RepetitionMemory`` — so the
multi-process test is the one that matters, not the in-process one.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _struct(a: float = 3.3):
    from pymatgen.core import Lattice, Structure

    return Structure(
        Lattice.cubic(a), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )


def _reload(db: str):
    """Fresh module state bound to a given DB path."""
    for m in ("matrl.rubrics.global_diversity",):
        sys.modules.pop(m, None)
    os.environ["MATRL_GLOBAL_DIV_DB"] = db
    import matrl.rubrics.global_diversity as gd

    return gd


def test_marginal_decays_with_prior_count(tmp_path):
    gd = _reload(str(tmp_path / "d.sqlite"))
    s = _struct()
    # Same structure scored in three successive batches.
    r1 = asyncio.run(gd.global_diversity_reward([{"structure": s}]))
    r2 = asyncio.run(gd.global_diversity_reward([{"structure": s}]))
    r3 = asyncio.run(gd.global_diversity_reward([{"structure": s}]))
    assert r1 == [1.0]
    assert r2 == [0.5]
    assert r3 == pytest.approx([1 / 3])


def test_identical_keys_in_one_batch_share_the_prior(tmp_path):
    """Credit must not depend on position within a batch — that would inject
    ordering noise into the GRPO advantage for no signal."""
    gd = _reload(str(tmp_path / "d.sqlite"))
    s = _struct()
    out = asyncio.run(gd.global_diversity_reward([{"structure": s}, {"structure": s}]))
    assert out == [1.0, 1.0]
    # ...but both occurrences were recorded, so the next batch sees 2.
    nxt = asyncio.run(gd.global_diversity_reward([{"structure": s}]))
    assert nxt == pytest.approx([1 / 3])


def test_varies_within_a_group(tmp_path):
    """The GRPO requirement: a group containing a repeat and a fresh structure
    must NOT get uniform credit, or the advantage carries no gradient."""
    gd = _reload(str(tmp_path / "d.sqlite"))
    from pymatgen.core import Lattice, Structure

    # A DIFFERENT COMPOUND, not the same one rescaled: the key is
    # (reduced_formula, spacegroup), and StructureMatcher normalises scale too,
    # so NaCl at a=3.3 and a=4.7 are legitimately the same structure.
    seen = _struct(3.3)
    fresh = Structure(
        Lattice.cubic(4.2), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    assert gd.structural_key(seen) != gd.structural_key(fresh)
    asyncio.run(gd.global_diversity_reward([{"structure": seen}]))  # burn one
    out = asyncio.run(
        gd.global_diversity_reward([{"structure": seen}, {"structure": fresh}])
    )
    assert out[0] < out[1], "repeat must score below fresh inside one group"


def test_disabled_by_env(tmp_path):
    gd = _reload(str(tmp_path / "d.sqlite"))
    os.environ["MATRL_GLOBAL_DIVERSITY"] = "0"
    try:
        out = asyncio.run(gd.global_diversity_reward([{"structure": _struct()}]))
        assert out == [0.0]
    finally:
        os.environ.pop("MATRL_GLOBAL_DIVERSITY", None)


def test_none_structure_scores_zero(tmp_path):
    gd = _reload(str(tmp_path / "d.sqlite"))
    assert asyncio.run(gd.global_diversity_reward([{"structure": None}])) == [0.0]


def test_composition_key_is_ratio_class(tmp_path):
    """698/736 stable uncond structures were ABC; this term keys on the ratio."""
    gd = _reload(str(tmp_path / "d.sqlite"))
    from pymatgen.core import Lattice, Structure

    nacl = Structure(Lattice.cubic(3.3), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    kbr = Structure(Lattice.cubic(4.1), ["K", "Br"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    assert gd.composition_key(nacl) == gd.composition_key(kbr) == "AB"
    # Different elements, same ratio class -> the second is a repeat.
    first = asyncio.run(gd.composition_diversity_reward([{"structure": nacl}]))
    second = asyncio.run(gd.composition_diversity_reward([{"structure": kbr}]))
    assert first == [1.0] and second == [0.5]


def test_shared_across_processes(tmp_path):
    """THE test: two separate processes must see one history.

    A per-process dict (RepetitionMemory's design) passes every test above and
    fails this one — which is precisely the bug that let cross-group
    duplication survive three rounds of countermeasures.
    """
    import subprocess

    db = str(tmp_path / "shared.sqlite")
    prog = (
        "import asyncio,os,sys,json;"
        f"sys.path.insert(0,{str(REPO)!r});"
        f"os.environ['MATRL_GLOBAL_DIV_DB']={db!r};"
        "from pymatgen.core import Lattice, Structure;"
        "import matrl.rubrics.global_diversity as gd;"
        "s=Structure(Lattice.cubic(3.3),['Na','Cl'],[[0,0,0],[0.5,0.5,0.5]]);"
        "print(json.dumps(asyncio.run(gd.global_diversity_reward([{'structure':s}]))))"
    )
    exe = str(REPO / ".venv" / "bin" / "python")
    a = subprocess.run([exe, "-c", prog], capture_output=True, text=True, timeout=300)
    b = subprocess.run([exe, "-c", prog], capture_output=True, text=True, timeout=300)
    assert a.returncode == 0, a.stderr[-2000:]
    assert b.returncode == 0, b.stderr[-2000:]
    first = json.loads(a.stdout.strip().splitlines()[-1])
    second = json.loads(b.stdout.strip().splitlines()[-1])
    assert first == [1.0], first
    assert second == [0.5], f"second PROCESS saw no shared history: {second}"


def test_registered_only_when_weighted():
    """Zero weight must not add the term (each call is a SQLite round-trip),
    and every existing config must stay bit-identical."""
    import inspect

    from matrl.rubrics import builder

    src = inspect.getsource(builder.build_phase1_rubric)
    assert 'w["global_diversity"] != 0.0' in src
    assert builder.PHASE1_WEIGHTS["global_diversity"] == 0.0
    assert builder.PHASE1_WEIGHTS["composition_diversity"] == 0.0


def test_unknown_weight_still_raises():
    from matrl.rubrics.builder import PHASE1_WEIGHTS

    assert "global_diversity" in PHASE1_WEIGHTS, (
        "the r10 config passes this override; an unknown key raises ValueError"
    )
