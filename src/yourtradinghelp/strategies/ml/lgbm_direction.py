"""Strategy 12: `lgbm_direction@h1` (spec 6.3.1).

Label: y_t = 1 if open[t+1+h] / open[t+1] - 1 > cost_threshold (the return a next-open fill can
earn). All features are known at the close of t and normalised (ratios, not levels). The model is
fitted walk-forward by the runner (`fit` on the training window, purge h+1), so `generate` only
applies an already-fitted model row by row; it never fits and never looks at later rows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from yourtradinghelp.features.base import FeatureSpec, feature
from yourtradinghelp.strategies.base import Strategy, build_output, register

FEATURE_SETS = ("core", "core+pro")
HYPERPARAMS: dict[str, Any] = {  # fixed, never tuned on test data (spec 6.3.1)
    "objective": "binary",
    "num_leaves": 15,
    "learning_rate": 0.03,
    "min_data_in_leaf": 50,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "feature_fraction": 0.8,
    "lambda_l2": 1.0,
    "seed": 7,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 1,
    "verbosity": -1,
}
N_ROUNDS = 300
MIN_TRAIN_ROWS = 100
BUY_ABOVE, SELL_BELOW = 0.55, 0.45

CATEGORY = {  # feature -> category, for the ablation (spec 6.3.1)
    **{f"ret_lag{i}": "momentum" for i in range(1, 11)},
    "rsi14": "momentum", "ppo_hist": "momentum",
    "atr_pct": "volatility", "bb_pctb": "volatility", "yz_vol20": "volatility", "vol_pctile": "volatility",
    "sma20_dist": "trend", "sma50_dist": "trend", "sma200_dist": "trend", "adx14": "trend",
    "kama_er": "trend", "kalman_slope": "trend",
    "volume_z20": "volume", "rvol20": "volume", "avwap_dist": "volume",
    "day_of_week": "statistical",
}  # fmt: skip
CORE_FEATURES = [
    *(f"ret_lag{i}" for i in range(1, 11)),
    "rsi14", "ppo_hist", "atr_pct", "bb_pctb", "adx14", "sma20_dist", "sma50_dist", "sma200_dist",
    "yz_vol20", "volume_z20", "day_of_week",
]  # fmt: skip
PRO_FEATURES = ["kama_er", "kalman_slope", "vol_pctile", "rvol20", "avwap_dist"]


class LgbmParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    h: int = Field(1, ge=1, le=20)
    feature_set: str = "core"
    drop: str = ""  # one category to drop (ablation), "" for none
    cost_threshold: float = Field(0.001, ge=0)


def auc_score(y: np.ndarray, p: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney U); 0.5 when one class is missing."""
    y = np.asarray(y).astype(bool)
    pos, neg = int(y.sum()), int((~y).sum())
    if pos == 0 or neg == 0:
        return 0.5
    ranks = pd.Series(np.asarray(p)).rank(method="average").to_numpy()
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


@register
class LgbmDirection(Strategy):
    id = "lgbm_direction"
    family = "ml"
    params_model = LgbmParams
    regime_affinity = {"TREND_UP": 0.7, "TREND_DOWN": 0.7, "RANGE": 0.7, "HIGH_VOL": 0.5}
    styles = {"position", "swing"}
    asset_classes = {"equity", "etf_index", "crypto", "commodity", "fx"}

    def __init__(self, **params: Any) -> None:
        super().__init__(**params)
        if self.p.feature_set not in FEATURE_SETS:
            raise ValueError(f"feature_set must be one of {FEATURE_SETS}")
        if self.p.drop and self.p.drop not in set(CATEGORY.values()):
            raise ValueError(f"unknown category {self.p.drop!r}")
        self.model: Any = None  # lightgbm.Booster; lightgbm is imported lazily (start-up time)
        self.shuffle_labels: int | None = None  # test hook: permute training labels (leakage test)
        self.artifact_dir: Path | None = None  # set by the runner: models/lgbm/{symbol}
        self.fits: list[str] = []

    @property
    def purge(self) -> int:  # type: ignore[override]
        return int(self.p.h) + 1

    @property
    def key(self) -> str:
        k = f"lgbm_direction@h{self.p.h}"
        if self.p.feature_set != "core" or self.p.drop:
            k += f"_{self.p.feature_set}_{self.p.drop}"
        return k

    @property
    def feature_names(self) -> list[str]:
        names = list(CORE_FEATURES) + (PRO_FEATURES if self.p.feature_set == "core+pro" else [])
        return [n for n in names if CATEGORY[n] != self.p.drop]

    def warmup(self) -> int:
        return 252 if self.p.feature_set == "core+pro" else 201

    def is_trainable(self) -> bool:
        return True

    def required_features(self) -> list[FeatureSpec]:
        specs = [
            feature("sma", alias="sma20", n=20), feature("sma", alias="sma50", n=50),
            feature("sma", alias="sma200", n=200), feature("rsi", alias="rsi", n=14),
            feature("macd", alias="macd"), feature("atr", alias="atr", n=14),
            feature("bbands", alias="bb"), feature("adx", alias="adx", n=14),
            feature("yang_zhang", alias="yz", n=20),
        ]  # fmt: skip
        if self.p.feature_set == "core+pro":
            specs += [
                feature("kama", alias="kama"), feature("kalman_trend", alias="kal"),
                feature("rvol", alias="rvol", n=20), feature("anchored_vwap", alias="avwap"),
            ]  # fmt: skip
        return specs

    # ---- features ----------------------------------------------------------------
    def build_features(self, df: pd.DataFrame) -> pd.DataFrame:
        c = df["close"]
        ret = np.log(c).diff()
        f: dict[str, pd.Series] = {f"ret_lag{i}": ret.shift(i - 1) for i in range(1, 11)}
        f["rsi14"] = df["rsi.rsi"]
        f["ppo_hist"] = (
            100.0 * df["macd.hist"] / c
        )  # shortcut: MACD histogram as % of price stands in for the PPO histogram
        f["atr_pct"] = 100.0 * df["atr.atr"] / c
        f["bb_pctb"] = df["bb.pct_b"]
        f["adx14"] = df["adx.adx"]
        for n in (20, 50, 200):
            f[f"sma{n}_dist"] = c / df[f"sma{n}.sma"] - 1.0
        f["yz_vol20"] = df["yz.vol"]
        v = df["volume"]
        f["volume_z20"] = (
            ((v - v.rolling(20, min_periods=20).mean()) / v.rolling(20, min_periods=20).std(ddof=0))
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .where(v.rolling(20, min_periods=20).mean().notna())
        )
        f["day_of_week"] = pd.Series(
            pd.DatetimeIndex(df.index).dayofweek.astype(float), index=df.index
        )
        if self.p.feature_set == "core+pro":
            f["kama_er"] = df["kama.er"]
            f["kalman_slope"] = df["kal.slope"] / c * 100.0
            f["vol_pctile"] = df["yz.vol"].rolling(252, min_periods=252).rank(pct=True)
            f["rvol20"] = df["rvol.rvol"]
            f["avwap_dist"] = c / df["avwap.year_start"] - 1.0
        return pd.DataFrame({k: f[k] for k in self.feature_names}, index=df.index)

    def labels(self, df: pd.DataFrame) -> pd.Series:
        o, h = df["open"], int(self.p.h)
        fwd = o.shift(-(1 + h)) / o.shift(-1) - 1.0
        out: pd.Series = (fwd > self.p.cost_threshold).astype(float).where(fwd.notna())
        return out

    # ---- training ----------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> None:
        x, y = self.build_features(df), self.labels(df)
        ok = x.notna().all(axis=1) & y.notna()
        x, y = x[ok], y[ok]
        if len(x) < MIN_TRAIN_ROWS or y.nunique() < 2:
            self.model = None
            return
        yv = y.to_numpy()
        if self.shuffle_labels is not None:
            yv = np.random.default_rng(self.shuffle_labels).permutation(yv)
        import lightgbm as lgb  # lazy: engine_main preloads it off the start-up path

        self.model = lgb.train(
            HYPERPARAMS,
            lgb.Dataset(x.to_numpy(), label=yv, feature_name=list(x.columns)),
            num_boost_round=N_ROUNDS,
        )
        end = str(pd.Timestamp(df.index[-1]).date())
        self.fits.append(end)
        if self.artifact_dir is not None:
            self.artifact_dir.mkdir(parents=True, exist_ok=True)
            self.model.save_model(str(self.artifact_dir / f"{end}.txt"))
            meta = {
                "features": list(x.columns),
                "train_start": str(pd.Timestamp(df.index[0]).date()),
                "train_end": end,
                "rows": int(len(x)),
                "hyperparams": HYPERPARAMS,
                "rounds": N_ROUNDS,
            }
            (self.artifact_dir / f"{end}.json").write_text(
                json.dumps(meta, indent=2), encoding="utf-8"
            )

    # ---- signals -----------------------------------------------------------------
    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """P(up) per row (NaN where features are missing) and per-row contributions."""
        x = self.build_features(df)
        names = list(x.columns)
        p = np.full(len(x), np.nan)
        contrib = np.full((len(x), len(names)), np.nan)
        ok = x.notna().all(axis=1).to_numpy()
        if self.model is not None and ok.any():
            xv = x.to_numpy()[ok]
            p[ok] = self.model.predict(xv)
            contrib[ok] = self.model.predict(xv, pred_contrib=True)[:, :-1]
        return p, contrib, names

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        p, contrib, names = self.predict(df)
        x = self.build_features(df).to_numpy()
        action: list[str] = []
        reasons: list[str] = []
        evidence: list[dict[str, float]] = []
        for i in range(n):
            if np.isnan(p[i]):
                action.append("HOLD")
                reasons.append("model not trained" if self.model is None else "features not ready")
                evidence.append({})
                continue
            action.append("BUY" if p[i] > BUY_ABOVE else "SELL" if p[i] < SELL_BELOW else "HOLD")
            top = np.argsort(-np.abs(contrib[i]), kind="stable")[:3]
            ev = {"p_up": float(p[i])}
            parts = []
            for j in top:
                ev[names[j]] = float(x[i, j])
                ev[f"{names[j]}_contrib"] = float(contrib[i, j])
                parts.append(f"{names[j]} {x[i, j]:.2f} ({contrib[i, j]:+.2f})")
            reasons.append(f"P(up)={p[i]:.2f}; drivers: " + ", ".join(parts))
            evidence.append(ev)
        conf = np.nan_to_num(np.abs(p - 0.5) * 2.0, nan=0.0)
        return build_output(df.index, np.array(action, dtype=object), conf, reasons, evidence, 1)


def oos_auc(
    strategy: LgbmDirection, bars: pd.DataFrame, signals: pd.DataFrame, start: int
) -> float:
    """AUC of P(up) against the true labels over bars[start:] (rows with a known label)."""
    y = strategy.labels(bars).to_numpy()
    p = np.array([e.get("p_up", np.nan) for e in signals["evidence"]])
    m = ~np.isnan(y) & ~np.isnan(p)
    m[:start] = False
    return auc_score(y[m], p[m])


def run_ablation(
    bars: pd.DataFrame,
    costs: Any,
    params: Any,
    *,
    min_train: int = 504,
    test_block: int = 21,
    feature_set: str = "core",
) -> pd.DataFrame:
    """Drop one feature category at a time; report out-of-sample AUC and Sharpe against the full
    set (spec 6.3.1 feature ablation). Rows: `none` (baseline) then each category."""
    from yourtradinghelp.backtest.walkforward import run_walkforward

    cats = sorted(
        {CATEGORY[n] for n in (CORE_FEATURES + (PRO_FEATURES if feature_set == "core+pro" else []))}
    )
    rows = []
    for drop in ["", *cats]:
        s = LgbmDirection(feature_set=feature_set, drop=drop)
        wf = run_walkforward(
            bars, s, costs, params, symbol="X", min_train=min_train, test_block=test_block
        )
        first = wf.blocks[0].test_start
        rows.append(
            {
                "dropped": drop or "none",
                "auc": oos_auc(s, bars, wf.signals, first),
                "sharpe": wf.slices["full"].output.metrics["sharpe"],
            }
        )
    out = pd.DataFrame(rows)
    out["d_auc"] = out["auc"] - out["auc"].iloc[0]
    out["d_sharpe"] = out["sharpe"] - out["sharpe"].iloc[0]
    return out
