"""Statistical checks (spec 6.5, `stats.py`): bootstrap intervals, Deflated Sharpe, PBO, badge.

* `bootstrap_ci`: stationary block bootstrap (Politis and Romano), mean block 20, 2,000 resamples,
  95% interval for the Sharpe ratio and CAGR of a return series.
* `deflated_sharpe`: Bailey and Lopez de Prado (2014): the probability that the true Sharpe is
  above 0 after correcting for the number of trials, skew, kurtosis and sample length.
* `pbo`: combinatorially symmetric cross-validation (16 blocks) over the validation-slice returns
  of every configuration tested. Undefined with fewer than 10 configurations.
* `trust_badge`: robust only with DSR >= 0.95, PBO <= 0.5, 30 or more trades and an interval that
  excludes 0 (the Backtest Auditor reads the same function).

Pure numpy and scipy, seeded: the same inputs always give the same numbers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER = 0.5772156649015329
MIN_TRADES = 30
MIN_CONFIGS = 10


def sharpe_of(r: np.ndarray, periods: float = 1.0) -> float:
    r = np.asarray(r, dtype=float)
    sd = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
    return float(np.mean(r) / sd * math.sqrt(periods)) if sd > 0 else 0.0


def _cagr(r: np.ndarray, periods: float) -> float:
    n = len(r)
    g = float(np.prod(1.0 + r))
    return g ** (periods / n) - 1.0 if n and g > 0 else -1.0


def bootstrap_ci(
    r: np.ndarray,
    periods: float,
    *,
    n_boot: int = 2000,
    mean_block: int = 20,
    seed: int = 0,
    level: float = 0.95,
) -> dict[str, float]:
    """Interval of the annualised Sharpe and CAGR. Needs at least 20 returns, else NaN."""
    r = np.asarray(r, dtype=float)
    n = len(r)
    nan = float("nan")
    if n < 20:
        return {
            "sharpe_lo": nan,
            "sharpe_hi": nan,
            "cagr_lo": nan,
            "cagr_hi": nan,
            "sharpe_se": nan,
        }
    rng = np.random.default_rng(seed)
    p = 1.0 / max(mean_block, 1)
    # vectorised stationary bootstrap: positions advance by 1 unless a block restarts
    new = rng.random((n_boot, n)) < p
    new[:, 0] = True
    starts = rng.integers(0, n, size=(n_boot, n))
    step = np.arange(n)[None, :]
    last_start_col = np.maximum.accumulate(np.where(new, step, 0), axis=1)
    base = np.take_along_axis(starts, last_start_col, axis=1)
    idx = (base + (step - last_start_col)) % n
    s = r[idx]
    sd = s.std(axis=1, ddof=1)
    sh = np.where(sd > 0, s.mean(axis=1) / np.where(sd > 0, sd, 1.0) * math.sqrt(periods), 0.0)
    g = np.prod(1.0 + s, axis=1)
    cg = np.where(g > 0, np.abs(g) ** (periods / n) - 1.0, -1.0)
    a = (1.0 - level) / 2.0 * 100.0
    return {
        "sharpe_lo": float(np.percentile(sh, a)), "sharpe_hi": float(np.percentile(sh, 100 - a)),
        "cagr_lo": float(np.percentile(cg, a)), "cagr_hi": float(np.percentile(cg, 100 - a)),
        "sharpe_se": float(np.std(sh, ddof=1)),
    }  # fmt: skip


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """SR0: the Sharpe (per period) expected from the best of `n_trials` random strategies."""
    if n_trials <= 1:
        return 0.0
    sd = math.sqrt(max(var_sr, 0.0))
    return float(
        sd
        * (
            (1.0 - EULER) * norm.ppf(1.0 - 1.0 / n_trials)
            + EULER * norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        )
    )


def deflated_sharpe(r: np.ndarray, n_trials: int, trial_sharpes: np.ndarray | None = None) -> float:
    """Probability that the true Sharpe of `r` exceeds what `n_trials` random trials would give.

    `trial_sharpes` (per-period Sharpe of every trial) gives the variance across trials; without
    them the sampling variance of one Sharpe, 1 / (T - 1), stands in for it.
    """
    r = np.asarray(r, dtype=float)
    t = len(r)
    if t < 3 or float(np.std(r, ddof=1)) == 0.0:
        return 0.0
    sr = sharpe_of(r)
    g3 = float(skew(r))
    g4 = float(kurtosis(r, fisher=False))
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        var_sr = float(np.var(np.asarray(trial_sharpes, dtype=float), ddof=1))
    else:
        var_sr = 1.0 / (t - 1)
    sr0 = expected_max_sharpe(max(int(n_trials), 1), var_sr)
    denom = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr
    if denom <= 0:
        return 0.0
    z = (sr - sr0) * math.sqrt(t - 1) / math.sqrt(denom)
    return float(norm.cdf(z))


@dataclass(frozen=True)
class PboResult:
    pbo: float | None  # None when fewer than MIN_CONFIGS configurations (undefined)
    n_configs: int
    n_splits: int
    logits_mean: float | None = None


def pbo(returns: np.ndarray, blocks: int = 16) -> PboResult:
    """Probability of backtest overfitting by combinatorially symmetric cross-validation.

    `returns` is T x N: the validation-slice returns of N tested configurations. The T rows are
    cut into `blocks` equal contiguous blocks; for each of the C(blocks, blocks/2) ways to choose
    half of them as in-sample, the best in-sample configuration (Sharpe) is ranked among all
    configurations out of sample. PBO is the share of splits where it ranks below the median.
    """
    m = np.asarray(returns, dtype=float)
    if m.ndim != 2:
        raise ValueError("returns must be a T x N matrix")
    t, n = m.shape
    if n < MIN_CONFIGS:
        return PboResult(None, n, 0)
    if blocks < 2 or blocks % 2 or t < blocks * 2:
        return PboResult(None, n, 0)
    size = t // blocks
    m = m[: size * blocks]
    b = m.reshape(blocks, size, n)
    s1 = b.sum(axis=1)  # blocks x N
    s2 = (b * b).sum(axis=1)

    # every split at once: a 0/1 matrix (splits x blocks) times the per-block sums
    sel = np.zeros((math.comb(blocks, blocks // 2), blocks))
    for k, ins in enumerate(combinations(range(blocks), blocks // 2)):
        sel[k, list(ins)] = 1.0
    cnt = size * (blocks // 2)

    def sharpes(mask: np.ndarray) -> np.ndarray:
        mean = (mask @ s1) / cnt
        var = ((mask @ s2) - cnt * mean * mean) / (cnt - 1)
        return np.where(var > 1e-18, mean / np.sqrt(np.maximum(var, 1e-18)), 0.0)

    ins_sh, oos_sh = sharpes(sel), sharpes(1.0 - sel)
    best = np.argmax(ins_sh, axis=1)
    ob = oos_sh[np.arange(len(sel)), best][:, None]
    rank = (oos_sh < ob).sum(axis=1) + 0.5 * ((oos_sh == ob).sum(axis=1) - 1) + 1.0
    omega = rank / (n + 1.0)
    logits = np.log(omega / (1.0 - omega))
    return PboResult(float((omega < 0.5).mean()), n, len(sel), float(logits.mean()))


def trust_badge(
    *,
    dsr: float | None,
    pbo_value: float | None,
    n_trades: int,
    ci_low: float | None,
    dsr_min: float = 0.95,
    pbo_max: float = 0.5,
) -> dict[str, Any]:
    """`robust` only when every check passes; `insufficient evidence` under 30 trades."""
    reasons: list[str] = []
    if n_trades < MIN_TRADES:
        return {
            "badge": "insufficient evidence",
            "reasons": [f"{n_trades} trades, need {MIN_TRADES}"],
        }
    if dsr is None or dsr < dsr_min:
        reasons.append("Deflated Sharpe below " + f"{dsr_min:.2f}")
    if pbo_value is None:
        reasons.append(f"PBO undefined (fewer than {MIN_CONFIGS} configurations tested)")
    elif pbo_value > pbo_max:
        reasons.append(f"PBO above {pbo_max:.2f}")
    if ci_low is None or not ci_low > 0:
        reasons.append("Sharpe interval includes 0")
    return {"badge": "robust" if not reasons else "not robust", "reasons": reasons}
