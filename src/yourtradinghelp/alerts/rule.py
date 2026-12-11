"""Alert rule (spec 6.7): alert only when the ensemble action changes for a symbol, or the
confidence crosses 0.6 upward. Dedupe on (symbol, ts, action) happens in the dispatcher.

A symbol with no earlier signal never alerts (silent baseline): there is nothing to change from.
"""

from __future__ import annotations

CONF_THRESHOLD = 0.6


def alert_reason(
    prev_action: str | None,
    prev_confidence: float | None,
    action: str,
    confidence: float,
    threshold: float = CONF_THRESHOLD,
) -> str | None:
    """`"action_change"`, `"confidence_cross"` or None."""
    if prev_action is None:
        return None
    if prev_action != action:
        return "action_change"
    if prev_confidence is not None and prev_confidence < threshold <= confidence:
        return "confidence_cross"
    return None
