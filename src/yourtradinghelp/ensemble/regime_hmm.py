"""HMM regime detector (spec 6.4, `regime_hmm.py`), causal by construction.

* Model: a 4-state Gaussian HMM (diagonal covariances) on daily return, Yang-Zhang volatility (20),
  ADX(14) and the distance to SMA50, z-scored with the TRAINING window's mean and std.
* Training: walk-forward, expanding window, refitted every 63 bars, Baum-Welch with a fixed seed.
  `hmmlearn` is not a dependency (it needs a C compiler on Windows), so EM and the forward
  recursion are written here; only FILTERED probabilities (forward algorithm) are ever used,
  never smoothed posteriors or Viterbi paths.
* Labels per fit, from emission parameters, never from state indices: the highest return-volatility
  state is HIGH_VOL (tie: lower mean). The other three by mean return m1 < m2 < m3 with pooled
  within-state return std s: TREND_UP is m3's state only if m3 > +0.1 s, TREND_DOWN is m1's only
  if m1 < -0.1 s, every other state is RANGE (their probabilities are summed).
* Matching: each refit's states are matched to the previous fit's by the Hungarian assignment on the
  z-scored (mean, vol) pairs, so the state identity (and the filtered history) carries across.
* Hysteresis: the label switches only when another label's probability is above 0.6 for 2 bars in
  a row. Before the first fit (252 bars) the label is RANGE.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from yourtradinghelp.core.enums import Regime
from yourtradinghelp.features.base import feature
from yourtradinghelp.features.pipeline import FeatureStore

LABELS: tuple[Regime, ...] = ("TREND_UP", "TREND_DOWN", "RANGE", "HIGH_VOL")
SPECS = [
    feature("yang_zhang", alias="yz", n=20),
    feature("adx", alias="adx", n=14),
    feature("sma", alias="sma50", n=50),
]
MIN_FIT = 252
EPS = 1e-6


def hmm_features(bars: pd.DataFrame) -> pd.DataFrame:
    f = FeatureStore(bars).frame(SPECS)
    c = f["close"].astype(float)
    return pd.DataFrame(
        {
            "ret": c.pct_change(),
            "vol": f["yz.vol"],
            "adx": f["adx.adx"],
            "dist": c / f["sma50.sma"] - 1.0,
        },
        index=bars.index,
    )


@dataclass
class GaussianHMM:
    start: np.ndarray  # K
    trans: np.ndarray  # K x K
    means: np.ndarray  # K x D (z units)
    vars: np.ndarray  # K x D

    @property
    def k(self) -> int:
        return len(self.start)

    def log_emission(self, x: np.ndarray) -> np.ndarray:
        """T x K log densities."""
        d = x[:, None, :] - self.means[None, :, :]
        out: np.ndarray = -0.5 * (
            np.log(2 * np.pi * self.vars)[None] + d * d / self.vars[None]
        ).sum(axis=2)
        return out

    def filtered(self, x: np.ndarray, prior: np.ndarray | None = None) -> np.ndarray:
        """Forward algorithm: P(state_t | x_1..x_t) for every t (T x K). Row t uses rows <= t."""
        le = self.log_emission(x)
        out = np.empty_like(le)
        p = self.start if prior is None else prior @ self.trans
        for t in range(len(x)):
            if t > 0:
                p = out[t - 1] @ self.trans
            a = p * np.exp(le[t] - le[t].max())
            s = a.sum()
            out[t] = a / s if s > 0 else np.full(self.k, 1.0 / self.k)
        return out

    def permuted(self, perm: np.ndarray) -> GaussianHMM:
        """The same model with states reordered: new state i = old state perm[i]."""
        return GaussianHMM(
            self.start[perm], self.trans[np.ix_(perm, perm)], self.means[perm], self.vars[perm]
        )


def fit_hmm(
    x: np.ndarray, k: int = 4, *, seed: int = 0, iters: int = 60, init: GaussianHMM | None = None
) -> GaussianHMM:
    """Baum-Welch (scaled forward-backward) with a fixed seed. Training only: smoothed posteriors
    are used inside EM on the training window, never for labels."""
    rng = np.random.default_rng(seed)
    t, d = x.shape
    order = np.argsort(x[:, 1])  # spread the initial means over the volatility feature
    picks = order[np.linspace(0, t - 1, k).astype(int)]
    means = x[picks] + rng.normal(0, 0.01, (k, d))
    var = np.tile(x.var(axis=0) + EPS, (k, 1))
    trans = np.full((k, k), 0.1 / (k - 1))
    np.fill_diagonal(trans, 0.9)
    start = np.full(k, 1.0 / k)
    m = GaussianHMM(start, trans, means, var) if init is None else init
    prev = -np.inf
    # shortcut: a warm-started refit runs at most 8 EM steps (pure-Python recursions are slow);
    # raise this if refits are seen not to converge
    for _ in range(iters if init is None else min(iters, 8)):
        le = m.log_emission(x)
        mx = le.max(axis=1, keepdims=True)
        b = np.exp(le - mx)
        alpha = np.empty((t, k))
        c = np.empty(t)
        a = m.start * b[0]
        c[0] = a.sum()
        alpha[0] = a / c[0]
        for i in range(1, t):
            a = (alpha[i - 1] @ m.trans) * b[i]
            c[i] = a.sum()
            alpha[i] = a / c[i]
        beta = np.ones((t, k))
        for i in range(t - 2, -1, -1):
            beta[i] = (m.trans @ (b[i + 1] * beta[i + 1])) / c[i + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi = m.trans * (alpha[:-1].T @ ((b[1:] * beta[1:]) / c[1:, None]))
        ll = float(np.log(c).sum() + mx.sum())
        w = gamma.sum(axis=0) + EPS
        new_means = (gamma.T @ x) / w[:, None]
        new_var = (gamma.T @ (x * x)) / w[:, None] - new_means**2
        new_var = np.maximum(new_var, 1e-3)
        new_trans = xi / np.maximum(xi.sum(axis=1, keepdims=True), EPS)
        m = GaussianHMM(gamma[0] + EPS, new_trans, new_means, new_var)
        m.start = m.start / m.start.sum()
        if ll - prev < 1e-3 * t / 1000:
            break
        prev = ll
    return m


def state_params(m: GaussianHMM, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """K x 2: each state's mean daily return and return volatility in raw units."""
    mean_ret = m.means[:, 0] * sd[0] + mu[0]
    vol = np.sqrt(m.vars[:, 0]) * sd[0]
    return np.column_stack([mean_ret, vol])


def label_states(params: np.ndarray, weights: np.ndarray | None = None) -> list[Regime]:
    """The spec's label rule from (mean, vol) per state; independent of the state order."""
    k = len(params)
    mean, vol = params[:, 0], params[:, 1]
    hv = max(range(k), key=lambda i: (vol[i], -mean[i]))
    rest = sorted((i for i in range(k) if i != hv), key=lambda i: mean[i])
    w = np.ones(k) if weights is None else np.asarray(weights, float)
    pooled = float(np.sqrt(np.sum(w[rest] * vol[rest] ** 2) / np.sum(w[rest])))
    out: list[Regime] = ["RANGE"] * k
    out[hv] = "HIGH_VOL"
    if mean[rest[-1]] > 0.1 * pooled:
        out[rest[-1]] = "TREND_UP"
    if mean[rest[0]] < -0.1 * pooled:
        out[rest[0]] = "TREND_DOWN"
    return out


def match_states(prev: np.ndarray, new: np.ndarray) -> np.ndarray:
    """perm with new state perm[i] taking the identity of previous state i (Hungarian on the
    z-scored (mean, vol) pairs)."""
    from scipy.optimize import linear_sum_assignment

    both = np.vstack([prev, new])
    mu, sd = both.mean(axis=0), both.std(axis=0) + 1e-12
    p, q = (prev - mu) / sd, (new - mu) / sd
    cost = np.linalg.norm(p[:, None, :] - q[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    perm = np.empty(len(prev), dtype=int)
    perm[rows] = cols
    return perm


def hysteresis(probs: pd.DataFrame, switch: float = 0.6, confirm: int = 2) -> pd.Series:
    """Label per bar: changes only after `confirm` bars in a row above `switch`."""
    cur: Regime = "RANGE"
    run_label: str | None = None
    run = 0
    out = []
    for row in probs.itertuples(index=False):
        d = dict(zip(probs.columns, row, strict=True))
        top = max(d, key=lambda k: d[k])
        if top != cur and d[top] > switch:
            run = run + 1 if run_label == top else 1
            run_label = top
            if run >= confirm:
                cur, run, run_label = top, 0, None  # type: ignore[assignment]
        else:
            run, run_label = 0, None
        out.append(cur)
    return pd.Series(out, index=probs.index, name="regime")


def detect_regime_hmm(
    bars: pd.DataFrame,
    *,
    states: int = 4,
    refit_every: int = 63,
    switch_prob: float = 0.6,
    confirm_bars: int = 2,
    seed: int = 0,
) -> tuple[pd.Series, pd.DataFrame]:
    """(labels, label probabilities) per bar, walk-forward. Bar t uses only bars <= t: each
    fit uses bars before its block, and the block's probabilities come from the forward pass."""
    f = hmm_features(bars)
    ok = f.notna().all(axis=1).to_numpy()
    x_all = f.to_numpy(float)
    n = len(f)
    probs = pd.DataFrame(0.0, index=bars.index, columns=list(LABELS))
    probs["RANGE"] = 1.0
    prev_params: np.ndarray | None = None
    last_model: GaussianHMM | None = None
    first_valid = int(np.argmax(ok)) if ok.any() else n
    start = first_valid + MIN_FIT
    for a in range(start, n, refit_every):
        tr = x_all[first_valid:a][ok[first_valid:a]]
        if len(tr) < MIN_FIT // 2:
            continue
        mu, sd = tr.mean(axis=0), tr.std(axis=0) + 1e-12
        # warm start from the previous fit (same seed path, deterministic); its z-scaling differs
        # slightly, EM corrects that within a few iterations
        m = fit_hmm((tr - mu) / sd, states, seed=seed, init=last_model)
        last_model = m
        params = state_params(m, mu, sd)
        if prev_params is not None:
            perm = match_states(prev_params, params)
            m, params = m.permuted(perm), params[perm]
        prev_params = params
        labels = label_states(params)
        b = min(a + refit_every, n)
        # run the filter from the start of the training data so the block starts warm
        seg = np.nan_to_num((x_all[first_valid:b] - mu) / sd)
        fp = m.filtered(seg)[a - first_valid :]
        block = np.zeros((b - a, len(LABELS)))
        for s, lab in enumerate(labels):
            block[:, LABELS.index(lab)] += fp[:, s]
        probs.iloc[a:b] = block
    return hysteresis(probs, switch_prob, confirm_bars), probs
