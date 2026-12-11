"""Grounding guard (spec 6.8.5): every number and evidence ID an agent writes must come from the
context slice it was given. Deterministic, no LLM.

Numbers match within +/-0.5% relative or +/-1 in the last displayed digit; a number written with
a percent sign also matches a stored fraction (0.095 is "9.5%"). Strategy keys, dates and other
identifiers are removed before numbers are read, so "sma_cross@20_50" is not two numbers.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

NUM = re.compile(
    r"(?<![\w.@/_-])[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|(?<![\w.@/_-])[-+]?\d+(?:\.\d+)?%?"
)
IDENT = re.compile(
    r"[A-Za-z_][\w.]*@[\w.]+|\d{4}-\d{2}-\d{2}(?:T[\d:]+Z?)?|\b[A-Za-z_]+\d+[\w.]*\b"
)
REL_TOL = 0.005


def _walk(node: Any, nums: list[float], strs: list[str]) -> None:
    if isinstance(node, bool) or node is None:
        return
    if isinstance(node, int | float):
        if math.isfinite(node):
            nums.append(float(node))
    elif isinstance(node, str):
        strs.append(node)
    elif isinstance(node, dict):
        for k, v in node.items():
            strs.append(str(k))
            _walk(v, nums, strs)
    elif isinstance(node, list | tuple):
        for v in node:
            _walk(v, nums, strs)


def _clean_text(text: str, known: set[str]) -> str:
    for k in sorted(known, key=len, reverse=True):
        text = text.replace(k, " ")
    return IDENT.sub(" ", text)


@dataclass
class SliceIndex:
    numbers: list[float]
    known: set[str]  # identifier-like strings: strategy keys, item ids, series ids, dates
    strings: set[str] = field(default_factory=set)


def index_slice(ctx: Any) -> SliceIndex:
    nums: list[float] = []
    strs: list[str] = []
    _walk(ctx, nums, strs)
    known = {s for s in strs if s and len(s) <= 60 and " " not in s and re.search(r"[\d@_]", s)}
    text = " ".join(strs)
    for m in NUM.finditer(_clean_text(text, known)):
        nums.append(_value(m.group(0))[0])
    return SliceIndex(sorted(set(nums)), known, set(strs))


def _value(tok: str) -> tuple[float, int, bool]:
    pct = tok.endswith("%")
    t = tok.rstrip("%").replace(",", "")
    dec = len(t.split(".")[1]) if "." in t else 0
    return float(t), dec, pct


def number_matches(x: float, decimals: int, pct: bool, pool: list[float]) -> bool:
    tol_digit = 10.0 ** (-decimals)
    cands = [x, -x]
    for v in pool:
        for c in (v, v * 100.0) if pct else (v,):
            for xv in cands:
                if abs(xv - c) <= max(REL_TOL * abs(c), tol_digit) + 1e-12:
                    return True
    return False


def texts_of(out: Any) -> list[str]:
    """Every string the agent wrote, in field order."""
    res: list[str] = []

    def go(n: Any) -> None:
        if isinstance(n, str):
            res.append(n)
        elif isinstance(n, dict):
            for v in n.values():
                go(v)
        elif isinstance(n, list):
            for v in n:
                go(v)

    go(out)
    return res


def numbers_in(out: Any, idx: SliceIndex) -> list[tuple[float, int, bool, str]]:
    found: list[tuple[float, int, bool, str]] = []
    skip = set(_id_fields(out))
    for s in texts_of(out):
        if s in skip:
            continue
        for m in NUM.finditer(_clean_text(s, idx.known)):
            v, dec, pct = _value(m.group(0))
            found.append((v, dec, pct, m.group(0)))
    # JSON numbers written as numbers (e.g. invalidation_level)
    return found + [(n, 6, False, str(n)) for n in _float_fields(out)]


def _float_fields(n: Any) -> list[float]:
    res: list[float] = []
    if isinstance(n, bool):
        return res
    if isinstance(n, float):
        res.append(n)
    elif isinstance(n, dict):
        for v in n.values():
            res += _float_fields(v)
    elif isinstance(n, list):
        for v in n:
            res += _float_fields(v)
    return res


def _id_fields(out: Any) -> list[str]:
    ids: list[str] = []
    if isinstance(out, dict):
        for k, v in out.items():
            if k in ("item_id", "strategy_key", "revise_target") and isinstance(v, str):
                ids.append(v)
            elif k in ("supporting_votes", "dissenting_votes", "stress_flags", "favoured_families"):
                ids += [x for x in v if isinstance(x, str)]
            else:
                ids += _id_fields(v)
    elif isinstance(out, list):
        for v in out:
            ids += _id_fields(v)
    return ids


@dataclass
class GroundingReport:
    bad_numbers: list[str] = field(default_factory=list)
    bad_ids: list[str] = field(default_factory=list)
    rule_violations: list[str] = field(default_factory=list)
    checked: int = 0
    matched: int = 0

    @property
    def ok(self) -> bool:
        return not (self.bad_numbers or self.bad_ids or self.rule_violations)

    @property
    def score(self) -> float:
        return 1.0 if self.checked == 0 else self.matched / self.checked

    def messages(self) -> list[str]:
        return (
            [f"number {n} is not in the context" for n in self.bad_numbers]
            + [f"id {i} is not in the context" for i in self.bad_ids]
            + self.rule_violations
        )


ID_FIELDS: dict[str, tuple[str, str]] = {
    # field name -> (kind, where the valid ids live in the slice)
    "item_id": ("news", "news_items"),
    "strategy_key": ("strategy", "votes"),
}


def valid_ids(ctx: dict[str, Any]) -> dict[str, set[str]]:
    return {
        "news": {str(i.get("item_id")) for i in ctx.get("news_items", [])},
        "strategy": {str(v.get("strategy_key")) for v in ctx.get("votes", [])}
        | {str(a.get("strategy_key")) for a in (ctx.get("audit") or {}).get("per_strategy", [])},
        "series": set((ctx.get("macro") or {}).get("series_ids", [])),
        "event": {str(e.get("event_id")) for e in (ctx.get("market") or {}).get("schedule", [])}
        | {str(e.get("event_id")) for e in ctx.get("events", [])},
        "agent": set(ctx.get("findings", {}))
        | {
            "analyst",
            "news",
            "macro",
            "auditor",
            "risk",
            "brief",
            "stocks",
            "fx",
            "crypto",
            "commodities",
        },
    }


def check_ids(out: dict[str, Any], ctx: dict[str, Any]) -> list[str]:
    ids = valid_ids(ctx)
    bad: list[str] = []
    for it in out.get("key_items", []) or []:
        if str(it.get("item_id")) not in ids["news"]:
            bad.append(str(it.get("item_id")))
    for k in (out.get("supporting_votes") or []) + (out.get("dissenting_votes") or []):
        if k not in ids["strategy"]:
            bad.append(str(k))
    for it in out.get("per_strategy", []) or []:
        if str(it.get("strategy_key")) not in ids["strategy"]:
            bad.append(str(it.get("strategy_key")))
    for it in out.get("event_risk", []) or []:
        if str(it.get("event_id")) not in ids["event"]:
            bad.append(str(it.get("event_id")))
    for s in out.get("stress_flags", []) or []:
        if s not in ids["series"]:
            bad.append(str(s))
    t = out.get("revise_target")
    if t is not None and t not in ids["agent"]:
        bad.append(str(t))
    return bad


def check_output(agent: str, out: dict[str, Any], ctx: dict[str, Any]) -> GroundingReport:
    """Numbers and evidence ids of one agent's output against its own slice."""
    idx = index_slice(ctx)
    rep = GroundingReport()
    for v, dec, pct, tok in numbers_in(out, idx):
        rep.checked += 1
        if number_matches(v, dec, pct, idx.numbers):
            rep.matched += 1
        else:
            rep.bad_numbers.append(tok)
    ids = check_ids(out, ctx)
    rep.checked += len(ids)
    rep.bad_ids = ids
    return rep


def check_brief_rules(brief: dict[str, Any], ctx: dict[str, Any]) -> list[str]:
    """The hard rules of spec 6.8.5 for the final brief."""
    sig = ctx.get("signal", {})
    v: list[str] = []
    if (
        float(sig.get("confidence", 1.0)) < 0.4
        and "weak" not in str(brief.get("headline", "")).lower()
    ):
        v.append("confidence is below 0.4: the headline must say the signal is weak")
    if (
        brief.get("evidence_quality") == "weak"
        and "weak" not in str(brief.get("summary", "")).lower()
    ):
        v.append("evidence quality is weak: the summary must say so")
    text = " ".join(texts_of(brief)).lower()
    for ev in ctx.get("events", []):
        if (
            float(ev.get("trading_days_away", 99)) <= 3
            and str(ev.get("event_id", "")).lower() not in text
        ):
            v.append(
                f"event {ev.get('event_id')} is within 3 trading days and must appear in the brief"
            )
    return v
