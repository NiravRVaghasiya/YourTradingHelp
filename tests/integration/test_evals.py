"""Agent evals (spec 11.5) on fake providers: targets, judge separation, fallback, ablation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from yourtradinghelp.core.config import load_config
from yourtradinghelp.evals import cases as C
from yourtradinghelp.evals.run import ablation, format_matrix, run_matrix

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def rows() -> list[dict[str, Any]]:
    cfg = load_config(ROOT / "config" / "yourtradinghelp.yaml")
    return run_matrix(cfg, ROOT / "config", None, ["fake"])


def test_cases_have_the_spec_sizes() -> None:
    assert (
        len(C.brief_cases(60)) == 60 and len(C.routing_cases()) == 50 and len(C.news_pairs()) == 150
    )
    assert len(C.macro_snapshots()) == 20
    a = C.auditor_cases()
    assert sum(c["weak"] for c in a) == 20 and sum(not c["weak"] for c in a) == 10
    kinds = {c.kind for c in C.brief_cases(60)}
    assert kinds == {"strong", "weak", "conflicting"} and {
        c.asset_class for c in C.brief_cases(60)
    } == set(C.ASSETS)


def test_every_row_meets_the_brief_and_agent_targets(rows: list[dict[str, Any]]) -> None:
    assert [r["model"].split(" ")[0] for r in rows] == [
        "cloud-preset",
        "local-model",
        "hallucinating-model",
        "fallback",
    ]
    for r in rows:
        assert all(r["targets_met"].values()), (
            r["model"],
            {k: v for k, v in r["targets_met"].items() if not v},
        )
        assert r["briefs"] == 60 and r["judge_faithfulness"] >= 4.5 and r["judge_clarity"] >= 4
        assert r["judge"] != "template" and r["judge"].startswith("judge/")
    assert "cloud-preset" in format_matrix(rows)


def test_local_model_needs_repair_calls_and_still_grounds(rows: list[dict[str, Any]]) -> None:
    cloud, local, _hallu, _fb = rows
    assert local["structured_repair_share"] > cloud["structured_repair_share"] == 0.0
    assert local["grounding_rate"] >= 0.98


def test_fallback_row_ran_on_the_local_model_without_template_sections(
    rows: list[dict[str, Any]],
) -> None:
    fb = rows[3]
    assert fb["template_sections"] == 0 and fb["grounding_rate"] >= 0.98


def test_judge_must_differ_from_the_model_under_test() -> None:
    cfg = load_config(ROOT / "config" / "yourtradinghelp.yaml")
    cfg.llm.aliases["judge"] = ["local/small"]  # the judge is the model under test
    with pytest.raises(ValueError, match="judge"):
        run_matrix(cfg, ROOT / "config", None, ["local/small"])


def test_ablation_reports_both_arms() -> None:
    cfg = load_config(ROOT / "config" / "yourtradinghelp.yaml")
    a = ablation(cfg, ROOT / "config", n=12)
    assert set(a) == {"4 agents", "12 agents"}
    assert a["12 agents"]["tokens_per_brief"] > a["4 agents"]["tokens_per_brief"]
    assert a["4 agents"]["grounding_rate"] >= 0.98 and a["12 agents"]["grounding_rate"] >= 0.98


def test_the_guard_catches_a_hallucinating_model(rows: list[dict[str, Any]]) -> None:
    h = rows[2]
    assert h["model"].startswith("hallucinating")
    assert h["grounding_rate"] >= 0.98 and all(h["targets_met"].values())
    # bad answers were regenerated with the guard's messages, which costs extra tokens
    assert h["tokens_per_brief"] > rows[0]["tokens_per_brief"]


def test_specialist_cases_are_fifteen_per_market() -> None:
    cs = C.specialist_cases()
    by = {a: sum(c["agent"] == a for c in cs) for a in ("stocks", "fx", "crypto", "commodities")}
    assert by == {"stocks": 15, "fx": 15, "crypto": 15, "commodities": 15}


def test_specialists_meet_the_key_factor_target(rows: list[dict[str, Any]]) -> None:
    for r in rows:
        assert r["specialist_cases"] == 60 and r["specialist_key_factor"] >= 0.9, r["model"]
        assert r["specialist_grounding"] >= 0.98


def test_matrix_across_the_routing_presets() -> None:
    cfg = load_config(ROOT / "config" / "yourtradinghelp.yaml")
    rows = run_matrix(cfg, ROOT / "config", None, ["presets"])
    names = [r["model"].split(" (")[0] for r in rows]
    assert names == [
        "preset: Free cloud",
        "preset: One key",
        "preset: Local only",
        "preset: EU only",
    ]
    for r in rows:
        assert all(r["targets_met"].values()), (r["model"], r["targets_met"])
        assert r["judge"] != r["model"]
