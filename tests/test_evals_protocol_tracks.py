"""evals/: protocol loading, track registry, property summary, report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals import report, tracks
from evals.judge import condition_of, in_condition, property_summary, relax_stats
from evals.protocol import load_protocol

PROTO = load_protocol()


# -- protocol ---------------------------------------------------------------


def test_protocol_is_plaidpp_exact():
    assert PROTO.relax.steps == 500
    assert PROTO.relax.fmax == 0.02
    assert PROTO.stability.stable == 0.0
    assert PROTO.stability.metastable == 0.1
    assert PROTO.judges.reference == "equflashv2"
    assert "esen" in PROTO.judges.heldout
    assert PROTO.judges.reference not in PROTO.judges.heldout


def test_stamp_changes_when_protocol_changes(tmp_path: Path):
    src = PROTO.path.read_text()
    p = tmp_path / "protocol.toml"
    p.write_text(src.replace("steps = 500", "steps = 200"))
    other = load_protocol(p)
    assert other.digest != PROTO.digest
    assert other.stamp()["protocol"]["relax"]["steps"] == 200


# -- tracks -----------------------------------------------------------------


def test_select_expands_families_and_lineages():
    sel = tracks.select("id,bulk", "both", PROTO)
    assert [t.name for t in sel] == ["st_id", "mt_id", "st_bulk", "mt_bulk"]
    assert [t.name for t in tracks.select(None, "mt", PROTO)] == [
        "mt_id", "mt_ood", "mt_uncond", "mt_bandgap", "mt_bulk"
    ]


def test_select_rejects_unknown():
    with pytest.raises(ValueError):
        tracks.parse_families("id,foo")
    with pytest.raises(ValueError):
        tracks.parse_lineages("multi")


def test_every_track_uses_the_honest_rubric():
    for t in tracks.select(None, None, PROTO):
        assert t.env_args["honest_stability"] is True


def test_max_turns_override_is_mt_only_and_leaves_protocol_alone():
    """Turn-limit ablation: --max-turns changes the MT env budget and nothing
    else (max_evaluations, protocol stamp untouched); ST tracks refuse it."""
    sel = tracks.select("id,bandgap", "mt", PROTO, max_turns=2)
    for t in sel:
        assert t.env_args["max_turns"] == 2
        assert t.env_args["max_evaluations"] == PROTO.multi_turn.max_evaluations
    assert sel[1].env_args["property_tools"] is True
    default = tracks.build_track("id", "mt", PROTO)
    assert default.env_args["max_turns"] == PROTO.multi_turn.max_turns
    with pytest.raises(ValueError):
        tracks.build_track("id", "st", PROTO, max_turns=2)
    with pytest.raises(ValueError):
        tracks.build_track("id", "mt", PROTO, max_turns=0)


def test_env_overrides_merge_last():
    t = tracks.build_track("ood", "mt", PROTO, env_overrides={"final_turn_propose_hint": True, "max_evaluations": 3})
    assert t.env_args["final_turn_propose_hint"] is True
    assert t.env_args["max_evaluations"] == 3
    assert t.env_args["wbm_parquet"]  # the family's own args survive


def test_reference_only_consensus_is_absent_not_vacuous():
    """With zero held-out judges 'unanimous' would be true for every rollout;
    report.py must see no consensus, not n."""
    r = {"consensus": {"judges": [], "n": 800, "stable": None, "metastable": None}}
    assert report._consensus(r, "stable") is None
    assert report._consensus(r, "metastable") is None


def test_multi_turn_carries_episode_budget():
    t = tracks.build_track("id", "mt", PROTO)
    assert t.env_id == "matrl-multiturn"
    assert t.env_args["max_turns"] == PROTO.multi_turn.max_turns
    assert t.env_args["max_evaluations"] == PROTO.multi_turn.max_evaluations
    assert "property_tools" not in t.env_args


def test_property_tracks_register_rewards_for_both_lineages():
    # The single-turn property tracks used to omit this and produced no
    # property column at all.
    for lineage in ("st", "mt"):
        for fam in ("bandgap", "bulk"):
            t = tracks.build_track(fam, lineage, PROTO)
            assert t.env_args["rubric_weight_overrides"] == tracks.PROPERTY_RUBRIC_WEIGHTS
            assert t.env_args["formula_frac"] == 0.0
            assert t.prop in ("band_gap", "bulk_modulus")
    assert tracks.build_track("bulk", "mt", PROTO).env_args["property_tools"] is True
    assert tracks.build_track("bulk", "st", PROTO).env_args.get("property_tools") is None


def test_bulk_condition_pins_the_plaidpp_bar():
    t = tracks.build_track("bulk", "st", PROTO)
    assert t.env_args["bulk_modulus_threshold_gpa"] == 325.0
    bg = tracks.build_track("bandgap", "st", PROTO)
    assert "band_gap_bin_name" not in bg.env_args  # ladder


def test_row_offset_complements_an_earlier_run():
    # The extra-samples lane: offset 100 + n 25 asks the env for prompts
    # 100..124, which pool with an earlier 100-prompt run of the same track
    # into one 125-prompt sample instead of repeating prompts 0..24.
    base = tracks.build_track("bandgap", "mt", PROTO)
    assert "eval_row_offset" not in base.env_args  # default path unchanged
    extra = tracks.build_track("bandgap", "mt", PROTO, 25, 100)
    assert extra.env_args["eval_row_offset"] == 100
    assert {k: v for k, v in extra.env_args.items() if k != "eval_row_offset"} == base.env_args
    assert tracks.select("bandgap", "mt", PROTO, 25, 100)[0].env_args["eval_row_offset"] == 100


def test_row_offset_rejected_when_every_prompt_is_identical():
    with pytest.raises(ValueError):
        tracks.build_track("uncond", "mt", PROTO, 25, 100)


def test_uncond_and_ood_args():
    assert tracks.build_track("uncond", "st", PROTO).env_args["unconditional_eval_n"] == PROTO.sampling.n_prompts
    assert tracks.build_track("ood", "st", PROTO).env_args["wbm_parquet"].endswith(".parquet")


def test_from_name_roundtrip():
    for t in tracks.select(None, None, PROTO):
        assert tracks.from_name(t.name, PROTO) == t


# -- judge helpers ----------------------------------------------------------


def test_condition_of_reads_bins_and_thresholds():
    assert condition_of({"target_type": "band_gap", "band_gap_bin": "wide",
                         "target_band_gap_min": 3.0, "target_band_gap_max": None}, "band_gap") == ("wide", 3.0, None)
    assert condition_of({"target_type": "bulk_modulus", "target_bulk_modulus_min_gpa": 325}, "bulk_modulus") == ("325", 325.0, None)
    assert condition_of({"target_type": "element_set"}, "band_gap") is None
    assert in_condition(3.5, 3.0, None) and not in_condition(2.9, 3.0, None)
    assert in_condition(2.0, 1.0, 3.0) and not in_condition(None, 1.0, 3.0)


def _row(bin_name, lo, hi, reward):
    return {"info": json.dumps({"target_type": "band_gap", "band_gap_bin": bin_name,
                                "target_band_gap_min": lo, "target_band_gap_max": hi}),
            "metrics": {"band_gap_target_reward": reward}}


def test_property_summary_counts_sun_and_hits():
    rows = [_row("wide", 3.0, None, 1.0), _row("wide", 3.0, None, 0.2),
            _row("moderate", 1.0, 3.0, 1.0), _row("low", 0.1, 1.0, 0.0)]
    preds = [{"value": 3.4}, {"value": 1.0}, {"value": 2.0}, None]
    flags = [{"stable": True, "sun": True}, {"stable": True, "sun": False},
             {"stable": False, "sun": False}, {"stable": False, "sun": False}]
    s = property_summary("band_gap", rows, preds, flags, PROTO)
    assert s["n_conditioned"] == 3          # the None prediction is excluded
    assert s["hits"] == 2 and s["hit_rate"] == round(2 / 3, 4)
    assert s["stable_hits"] == 1 and s["sun_hits"] == 1
    assert s["sun_hits_per_1000"] == 250.0   # 1 of 4 samples
    assert s["reward_hit_rate"] == 0.5       # 2 of 4 rollout rewards were 1.0
    assert s["hit_flags"] == "101-"
    assert s["per_condition"]["wide"] == {"n": 2, "judged": 2, "hits": 1, "stable_hits": 1,
                                          "sun_hits": 1, "reward_hits": 1, "reward_n": 2}
    # base rate = mean over judged rows of the protocol's per-bin base rates
    expected_base = (0.302 + 0.302 + 0.501) / 3
    assert s["base_rate"] == round(expected_base, 4)
    assert s["lift"] == round((2 / 3) / expected_base, 2)


def test_property_summary_off_equilibrium_is_a_miss():
    rows = [{"info": {"target_type": "bulk_modulus", "target_bulk_modulus_min_gpa": 325.0}, "metrics": {}}]
    s = property_summary("bulk_modulus", rows, [{"value": 400.0, "off_equilibrium": True}],
                         [{"stable": True, "sun": True}], PROTO)
    assert s["hits"] == 0 and s["hit_flags"] == "0"


def test_relax_stats_separates_converged_from_cap():
    res = [
        {"e_above_hull": 0.0, "relax_info": {"final_fmax": 0.015, "nsteps": 120}},
        {"e_above_hull": 0.2, "relax_info": {"final_fmax": 0.09, "nsteps": 500}},
        {"e_above_hull": None, "relax_info": {}},
        None,
    ]
    st = relax_stats(res, 0.02)
    assert st["relaxed"] == 2 and st["converged"] == 1 and st["hit_step_cap"] == 1
    assert st["converged_frac"] == 0.5 and st["nsteps_max"] == 500


# -- report -----------------------------------------------------------------


def _judge_entry(role, sun0, sun1, prop=None):
    e = {"role": role, "n": 4, "reconstructed": 4,
         "relax": {"converged_frac": 0.9},
         "timing": {"endpoints": {"relax": {"requests": 4, "failed_requests": 0}}},
         "stable": {"threshold": 0.0, "stable": sun0, "unique": sun0, "novel": sun0, "SUN": sun0},
         "metastable": {"threshold": 0.1, "stable": sun1, "unique": sun1, "novel": sun1, "SUN": sun1}}
    if prop:
        e["property"] = prop
    return e


def test_report_groups_by_protocol_and_renders_property_table(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    m = tmp_path / "rl-mt"
    (m / "raw").mkdir(parents=True)
    (m / "protocol.json").write_text(json.dumps(PROTO.stamp()))
    (m / "manifest.json").write_text(json.dumps({"name": "rl-mt", "model": "x", "mode": "local",
                                                 "started": "2026-09-10T00:00:00", "tracks": {"mt_bulk": {"status": "ok"}}}))
    prop = {"property": "bulk_modulus", "n_conditioned": 4, "hits": 2, "hit_rate": 0.5, "base_rate": 0.008, "lift": 62.5,
            "stable_hits": 1, "sun_hits": 1, "sun_hits_per_1000": 250.0, "reward_hit_rate": 0.25,
            "per_condition": {"325": {"n": 4, "judged": 4, "hits": 2, "stable_hits": 1, "sun_hits": 1, "reward_hits": 1, "reward_n": 4}},
            "hit_flags": "1100"}
    (m / "raw" / "mt_bulk.json").write_text(json.dumps({
        "track": "mt_bulk", "family": "bulk", "lineage": "mt", "property": "bulk_modulus", "submit_fallback": False,
        "n": 4, "reconstructed": 4,
        "judges": {"equflashv2": _judge_entry("reference", 2, 3, prop),
                   "orb-mpa": _judge_entry("heldout", 1, 2, prop),
                   "esen": _judge_entry("heldout", 1, 2, prop)},
        "consensus": {"judges": ["orb-mpa", "esen"], "n": 4,
                      "stable": {"SUN_unanimous": 1, "SUN_majority": 1, "SUN_any": 1},
                      "metastable": {"SUN_unanimous": 2, "SUN_majority": 2, "SUN_any": 2},
                      "property": {"sun_hits_unanimous": 1, "sun_hits_any": 1, "sun_hits_unanimous_per_1000": 250.0}},
    }))
    # a legacy dir without protocol.json must be ignored, not crash
    (tmp_path / "legacy" / "raw").mkdir(parents=True)

    out = report.build(tmp_path / "RESULTS.md")
    text = out.read_text()
    assert PROTO.name in text
    assert "### Multi-turn" in text and "### Single-turn" not in text
    assert "| `mt_bulk` | 4 | 4 | 2 (50.0%) | 1 (25.0%) | 1 (25.0%) | 1 (25.0%) |" in text
    assert "+25.0 pp" in text                       # reward-vs-held-out gap
    assert "| `mt_bulk` | all | 4 | 25.0% |" in text  # property table, REF reward hit
    assert "| `mt_bulk` | 325 | 4 |" in text
    assert "legacy" not in text.split("## ")[-1]


def test_report_suppresses_failed_pass(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    m = tmp_path / "base"
    (m / "raw").mkdir(parents=True)
    (m / "protocol.json").write_text(json.dumps(PROTO.stamp()))
    bad = _judge_entry("heldout", 0, 0)
    bad["suppressed"] = "90% of relax requests failed — re-run this pass"
    (m / "raw" / "st_id.json").write_text(json.dumps({
        "track": "st_id", "family": "id", "lineage": "st", "property": None, "submit_fallback": False,
        "n": 4, "reconstructed": 4,
        "judges": {"equflashv2": _judge_entry("reference", 2, 3), "orb-mpa": bad, "esen": _judge_entry("heldout", 1, 2)},
        "consensus": {"judges": ["orb-mpa", "esen"], "n": 4,
                      "stable": {"SUN_unanimous": 0, "SUN_majority": 0, "SUN_any": 1},
                      "metastable": {"SUN_unanimous": 0, "SUN_majority": 0, "SUN_any": 2}},
    }))
    text = report.build(tmp_path / "RESULTS.md").read_text()
    assert "Suppressed passes" in text
    assert "| `st_id` | 4 | 4 | 2 (50.0%) | – | 1 (25.0%) |" in text
