"""Headline sentiment scorers, score in [-1, 1].

`LexiconScorer` is the offline default (a small finance word list). `FinBertScorer` loads the
ProsusAI/finbert model through `transformers`, which needs torch and a model download: it is an
optional extra that this build does not install, so it is only covered by an import-failure test
(deviation 58).
"""

from __future__ import annotations

import re
from typing import Any, Protocol


class SentimentScorer(Protocol):
    name: str

    def score(self, texts: list[str]) -> list[float]: ...


POSITIVE = {"beats", "beat", "raises", "raised", "upgrade", "upgrades", "upgraded", "record", "strong", "surge", "surges", "growth", "profit", "buyback", "gains", "rally", "outperform", "wins", "approval", "approved"}  # fmt: skip
NEGATIVE = {"cuts", "cut", "weak", "downgrade", "downgrades", "downgraded", "falls", "fall", "plunge", "plunges", "loss", "losses", "probe", "lawsuit", "concerns", "miss", "misses", "recall", "fraud", "warning", "slump", "bankruptcy"}  # fmt: skip
_W = re.compile(r"[a-z]+")


class LexiconScorer:
    name = "lexicon"

    def score(self, texts: list[str]) -> list[float]:
        out = []
        for t in texts:
            w = _W.findall(t.lower())
            p, n = sum(x in POSITIVE for x in w), sum(x in NEGATIVE for x in w)
            out.append(
                0.0 if p + n == 0 else round((p - n) / (p + n) * min(1.0, 0.35 * (p + n) + 0.3), 3)
            )
        return out


class FinBertScorer:
    name = "finbert"

    def __init__(self, model: str = "ProsusAI/finbert") -> None:
        try:
            from transformers import pipeline  # type: ignore[import-not-found,unused-ignore]
        except ImportError as e:
            raise RuntimeError(
                "FinBERT needs the optional `transformers` and `torch` packages"
            ) from e
        self._pipe: Any = pipeline("text-classification", model=model, top_k=None)

    def score(self, texts: list[str]) -> list[float]:
        res = self._pipe(texts)
        out = []
        for r in res:
            d = {x["label"].lower(): float(x["score"]) for x in r}
            out.append(round(d.get("positive", 0.0) - d.get("negative", 0.0), 3))
        return out


def get_scorer(name: str = "lexicon") -> SentimentScorer:
    if name == "finbert":
        return FinBertScorer()
    return LexiconScorer()
