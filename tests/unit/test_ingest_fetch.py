from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from tests.helpers import make_bars
from yourtradinghelp.core.config import DataCfg, Finality
from yourtradinghelp.data.base import AdapterError, DataAdapter
from yourtradinghelp.data.fetch import adjustment_changed, fetch_symbol, fetch_with_fallback
from yourtradinghelp.data.ingest import IngestError, normalize_bars
from yourtradinghelp.data.store import Store
from yourtradinghelp.data.synthetic import SyntheticAdapter

FIN = Finality()


def _raw(n: int = 10) -> pd.DataFrame:
    return SyntheticAdapter().fetch("SPY", date(2024, 1, 2), date(2024, 1, 31)).head(n)


def _norm(raw: pd.DataFrame, fetched_at: datetime, **kw: object) -> tuple[pd.DataFrame, list[str]]:
    return normalize_bars(
        raw, symbol="SPY", timeframe="1d", source="synthetic", calendar="xnys",
        fetched_at=fetched_at, finality=FIN, **kw,
    )  # type: ignore[arg-type]  # fmt: skip


def test_finality_flags_follow_d4() -> None:
    raw = _raw(3)
    close = [
        datetime(2024, 1, 2, 21, 0, tzinfo=UTC),
        datetime(2024, 1, 3, 21, 0, tzinfo=UTC),
        datetime(2024, 1, 4, 21, 0, tzinfo=UTC),
    ]
    # fetched 29 min after the 3rd close: bars 1-2 final, bar 3 not final
    out, _ = _norm(raw, close[2] + timedelta(minutes=29))
    assert out["is_final"].tolist() == [True, True, False]
    out, _ = _norm(raw, close[2] + timedelta(minutes=30))
    assert out["is_final"].all()


def test_in_progress_bar_is_dropped() -> None:
    raw = _raw(3)
    third_close = datetime(2024, 1, 4, 21, 0, tzinfo=UTC)
    out, _ = _norm(raw, third_close - timedelta(hours=1))  # still open when fetched
    assert len(out) == 2
    assert (out["close_ts"] <= pd.Timestamp(third_close)).all()


def test_close_ts_and_open_use_calendar() -> None:
    out, _ = _norm(_raw(2), datetime(2030, 1, 1, tzinfo=UTC))
    assert out["ts"].iloc[0] == pd.Timestamp("2024-01-02 14:30", tz="UTC")
    assert out["close_ts"].iloc[0] == pd.Timestamp("2024-01-02 21:00", tz="UTC")
    assert (out["volume_kind"] == "real").all() and (out["session"] == "regular").all()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.__setitem__("low", d["low"] * 0 - 1),  # negative price
        lambda d: d.__setitem__("high", d["low"] - 0.5),  # high below low/open/close
        lambda d: d.__setitem__("volume", -1.0),
        lambda d: d.__setitem__("open", float("nan")),  # partial NaN row
    ],
)
def test_validation_rejects_bad_bars(mutate) -> None:  # type: ignore[no-untyped-def]
    raw = _raw(5)
    mutate(raw)
    with pytest.raises(IngestError):
        _norm(raw, datetime(2030, 1, 1, tzinfo=UTC))


def test_validation_drop_mode_and_duplicates() -> None:
    raw = _raw(5)
    raw.loc[2, "high"] = raw.loc[2, "low"] - 1
    out, warns = _norm(raw, datetime(2030, 1, 1, tzinfo=UTC), on_invalid="drop")
    assert len(out) == 4 and any("invalid" in w for w in warns)
    dup = pd.concat([_raw(3), _raw(1)], ignore_index=True)
    with pytest.raises(IngestError, match="duplicate"):
        _norm(dup, datetime(2030, 1, 1, tzinfo=UTC))


def test_non_session_days_dropped_and_gap_warning() -> None:
    raw = _raw(5)
    raw.loc[0, "ts"] = pd.Timestamp("2024-01-06")  # Saturday
    out, warns = _norm(raw, datetime(2030, 1, 1, tzinfo=UTC))
    assert len(out) == 4 and any("outside" in w for w in warns)
    far = pd.concat([_raw(2), _raw(2).assign(ts=pd.to_datetime(["2024-02-20", "2024-02-21"]))])
    _, warns = _norm(far, datetime(2030, 1, 1, tzinfo=UTC))
    assert any("gap of" in w for w in warns)


def test_intraday_requires_utc_aware_timestamps() -> None:
    raw = SyntheticAdapter().fetch("SPY", date(2024, 1, 2), date(2024, 1, 3), "5m")
    out, _ = normalize_bars(
        raw, symbol="SPY", timeframe="5m", source="synthetic", calendar="xnys",
        fetched_at=datetime(2030, 1, 1, tzinfo=UTC), finality=FIN,
    )  # fmt: skip
    assert len(out) == 78 * 2  # 6.5h / 5m per session
    assert (out["close_ts"] - out["ts"] == pd.Timedelta(minutes=5)).all()
    assert out["is_final"].all()
    with pytest.raises(IngestError, match="UTC-aware"):
        normalize_bars(
            raw.assign(ts=raw["ts"].dt.tz_localize(None)), symbol="SPY", timeframe="5m",
            source="synthetic", calendar="xnys", fetched_at=datetime(2030, 1, 1, tzinfo=UTC),
            finality=FIN,
        )  # fmt: skip


class _Fake(DataAdapter):
    name = "synthetic"
    asset_classes = {"equity"}  # type: ignore[assignment]

    def __init__(self, scale: float = 1.0, fail: bool = False) -> None:
        self.scale = scale
        self.fail = fail
        self.calls: list[tuple[date, date]] = []

    def fetch(self, symbol: str, start: date, end: date, interval: str = "1d") -> pd.DataFrame:
        self.calls.append((start, end))
        if self.fail:
            raise AdapterError("boom")
        df = SyntheticAdapter().fetch(symbol, start, end, interval)
        df["adj_close"] = df["close"] * self.scale
        return df


def test_incremental_fetch_uses_5_day_overlap(tmp_path: Path) -> None:
    cfg = DataCfg(history_years=1)
    with Store.open(tmp_path) as st:
        a = _Fake()
        t0 = datetime(2024, 6, 14, 12, tzinfo=UTC)
        r1 = fetch_symbol(st, a, "SPY", cfg=cfg, calendar="xnys", now=t0)
        assert r1.rows > 200 and not r1.full_refetch
        t1 = datetime(2024, 6, 21, 12, tzinfo=UTC)
        r2 = fetch_symbol(st, a, "SPY", cfg=cfg, calendar="xnys", now=t1)
        last = st.max_ts("SPY", "1d", "synthetic")
        assert last is not None and last.date() == date(2024, 6, 20)  # Jun 21 bar still open
        start2, _ = a.calls[-1]
        assert start2 == date(2024, 6, 13) - timedelta(days=5)  # max(ts) 06-13 minus 5 days
        assert 0 < r2.rows < 20


def test_adjustment_change_triggers_full_refetch(tmp_path: Path) -> None:
    cfg = DataCfg(history_years=1)
    with Store.open(tmp_path) as st:
        t0 = datetime(2024, 6, 14, 12, tzinfo=UTC)
        fetch_symbol(st, _Fake(1.0), "SPY", cfg=cfg, calendar="xnys", now=t0)
        n0 = len(st.read_bars("SPY", "1d"))
        # a dividend: every historical adj_close is rescaled
        r = fetch_symbol(
            st, _Fake(0.97), "SPY", cfg=cfg, calendar="xnys", now=t0 + timedelta(days=3)
        )
        assert r.full_refetch
        got = st.read_bars("SPY", "1d")
        assert len(got) >= n0 - 1
        assert ((got["adj_close"] / got["close"]).round(6) == 0.97).all()
        stored = make_bars(end=date(2020, 2, 28))
        assert not adjustment_changed(stored, stored)


def test_fallback_source_used_whole(tmp_path: Path) -> None:
    cfg = DataCfg(history_years=1)

    class Second(_Fake):
        name = "stooq"

    with Store.open(tmp_path) as st:
        res = fetch_with_fallback(
            st, [_Fake(fail=True), Second()], "SPY", cfg=cfg, calendar="xnys",
            now=datetime(2024, 6, 14, 12, tzinfo=UTC),
        )  # fmt: skip
        assert res.source == "stooq"
        assert set(st.read_bars("SPY", "1d")["source"]) == {"stooq"}
    with Store.open(tmp_path / "x") as st, pytest.raises(AdapterError):
        fetch_with_fallback(st, [_Fake(fail=True)], "SPY", cfg=cfg, calendar="xnys")
