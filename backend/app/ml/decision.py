"""Cost-sensitive multi-class decision rule (shared by training evaluation and runtime)."""
from __future__ import annotations

import numpy as np

LEVELS = [1, 2, 3, 4, 5]


def decision_from_proba(
    proba: np.ndarray,
    *,
    under_cost: float = 1.0,
    critical_under_cost: float = 2.0,
    over_cost: float = 1.0,
    classes: list[int] | None = None,
) -> np.ndarray:
    """Minimise expected cost. Under-triage (predicting a less urgent level than
    truth) costs more than over-triage, and even more when truth is Immediate/Emergent."""
    classes = classes or LEVELS
    proba = np.asarray(proba, dtype=float)
    k = len(classes)
    cost = np.zeros((k, k), dtype=float)
    for ti, true_level in enumerate(classes):
        for pi, pred_level in enumerate(classes):
            if pred_level == true_level:
                continue
            if pred_level > true_level:  # under-triage
                cost[ti, pi] = under_cost * (pred_level - true_level)
                if true_level <= 2:
                    cost[ti, pi] += critical_under_cost
            else:  # over-triage
                cost[ti, pi] = over_cost * (true_level - pred_level)
    expected = proba @ cost  # (n, n_pred)
    return np.asarray(classes)[expected.argmin(axis=1)]
