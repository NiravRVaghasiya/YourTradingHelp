from __future__ import annotations

import json

import pytest

from tests.golden.golden_case import GOLDEN, compute


def test_golden_sma_cross_metrics_do_not_drift() -> None:
    stored = json.loads(GOLDEN.read_text(encoding="utf-8"))
    now = compute()
    assert stored.keys() == now.keys()
    for case in stored:
        assert stored[case].keys() == now[case].keys()
        for k, v in stored[case].items():
            if v is None:
                assert now[case][k] is None, (case, k)
            else:
                assert now[case][k] == pytest.approx(v, rel=1e-9, abs=1e-12), (case, k)
