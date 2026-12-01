"""Uplift evaluation metrics implemented from scratch.

Treatment is a single binary indicator (any email = 1, No E-Mail = 0). Rows are ranked by
score in descending order; ties keep a stable order (same convention as scikit-uplift).
"""

from __future__ import annotations

import numpy as np

K_FRACTIONS: tuple[float, ...] = (0.10, 0.20, 0.30)


def rank_order(scores: np.ndarray) -> np.ndarray:
    """Indices that sort ``scores`` descending (stable mergesort, reversed)."""
    return np.argsort(np.asarray(scores), kind="mergesort")[::-1]


def qini_from_ranked(y_ranked: np.ndarray, t_ranked: np.ndarray) -> np.ndarray:
    """Qini values at every prefix size 0..n for already-ranked outcome/treatment arrays.

    ``Qini(q) = Y_t(q) - Y_c(q) * N_t(q) / N_c(q)``, and 0 wherever ``N_c(q) = 0``.
    Returns an array of length n+1 (first value is 0 for the empty prefix).
    """
    y = np.asarray(y_ranked, dtype=float)
    t = np.asarray(t_ranked, dtype=float)
    n_t = np.cumsum(t)
    n_c = np.cumsum(1.0 - t)
    y_t = np.cumsum(y * t)
    y_c = np.cumsum(y * (1.0 - t))
    ratio = np.divide(n_t, n_c, out=np.zeros_like(n_t), where=n_c > 0)
    qini = np.where(n_c > 0, y_t - y_c * ratio, 0.0)
    return np.concatenate(([0.0], qini))


def qini_curve(y: np.ndarray, t: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Qini curve over fractions q = 0, 1/n, ..., 1 after ranking by ``scores`` descending.

    Returns:
        ``(q, qini)`` arrays of length n+1; ``qini`` is in units of incremental outcomes.
    """
    y = np.asarray(y)
    t = np.asarray(t)
    order = rank_order(scores)
    qini = qini_from_ranked(y[order], t[order])
    q = np.arange(len(qini)) / (len(qini) - 1)
    return q, qini


def random_line(q: np.ndarray, qini: np.ndarray) -> np.ndarray:
    """Random-targeting line: straight from (0, 0) to (1, Qini(1))."""
    return np.asarray(q) * qini[-1]


def auuc_from_curve(q: np.ndarray, qini: np.ndarray) -> float:
    """AUUC from a Qini curve.

    AUUC = (1/n) * trapezoid area between the Qini curve and the random-targeting line,
    with x on the fraction scale q in [0, 1] and y in incremental outcomes. Dividing by
    the number of rows n converts incremental outcomes to incremental outcomes per row, so
    values are comparable across sample sizes. Random ranking gives 0 in expectation;
    a negative value means worse than random.
    """
    n = len(qini) - 1
    gap = qini - random_line(q, qini)
    area = float(np.sum((gap[1:] + gap[:-1]) / 2.0 * np.diff(q)))
    return area / n


def auuc(y: np.ndarray, t: np.ndarray, scores: np.ndarray) -> float:
    """Normalized area between the Qini curve and the random line (see ``auuc_from_curve``)."""
    q, qini = qini_curve(y, t, scores)
    return auuc_from_curve(q, qini)


def uplift_at_k_ranked(y_ranked: np.ndarray, t_ranked: np.ndarray, k: float) -> float:
    """Treated minus control outcome rate among the top ``floor(k * n)`` ranked rows."""
    m = int(np.floor(k * len(y_ranked)))
    y = np.asarray(y_ranked[:m], dtype=float)
    t = np.asarray(t_ranked[:m])
    if (t == 1).sum() == 0 or (t == 0).sum() == 0:
        return float("nan")
    return float(y[t == 1].mean() - y[t == 0].mean())


def uplift_at_k(y: np.ndarray, t: np.ndarray, scores: np.ndarray, k: float) -> float:
    """Uplift among the top k fraction: treated rate minus control rate."""
    order = rank_order(scores)
    return uplift_at_k_ranked(np.asarray(y)[order], np.asarray(t)[order], k)


def target_all_qini(y: np.ndarray, t: np.ndarray) -> float:
    """Qini at q = 1: incremental outcomes from treating the whole population."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t)
    return float(y[t == 1].sum() - y[t == 0].sum() * (t == 1).sum() / (t == 0).sum())


def auuc_tie_collapsed(y: np.ndarray, t: np.ndarray, scores: np.ndarray) -> float:
    """AUUC with the Qini curve evaluated only at distinct score thresholds.

    Same quantity as ``auuc`` (area between curve and random line, divided by n**2 when x is
    in row counts), but tied scores are collapsed into one point, so the trapezoid draws a
    single chord across each tied block. This is the scikit-uplift convention. It equals
    ``auuc`` exactly when all scores are distinct.
    """
    y, t, scores = np.asarray(y), np.asarray(t), np.asarray(scores)
    n = len(y)
    order = rank_order(scores)
    qini = qini_from_ranked(y[order], t[order])
    s_sorted = scores[order]
    last_of_block = np.r_[np.flatnonzero(np.diff(s_sorted)), n - 1]
    x = np.r_[0, last_of_block + 1].astype(float)
    v = qini[x.astype(int)]
    gap = v - x / n * qini[-1]
    area = float(np.sum((gap[1:] + gap[:-1]) / 2.0 * np.diff(x)))
    return area / n**2


def crosscheck_sklift(y: np.ndarray, t: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Compare this module against ``sklift.metrics`` on the same data.

    Returns:
        - ``max_abs_qini_diff``: max |difference| of Qini values at scikit-uplift's x points.
        - ``abs_auuc_diff_row``: row-by-row ``auuc`` vs scikit-uplift's area (per n**2).
          Differs when scores tie: the row-by-row curve is linear inside a tied block,
          scikit-uplift draws one chord across it.
        - ``abs_auuc_diff_collapsed``: ``auuc_tie_collapsed`` vs the same scikit-uplift area.
        - ``abs_qini_auc_score_diff``: tie-collapsed area divided by the perfect-curve area
          (perfect curve taken from scikit-uplift) vs ``sklift.metrics.qini_auc_score``.
        - ``n_rows``, ``n_distinct_scores``.
    """
    from sklift.metrics import perfect_qini_curve as sk_perfect
    from sklift.metrics import qini_auc_score as sk_qini_auc
    from sklift.metrics import qini_curve as sk_qini_curve

    y, t, scores = np.asarray(y), np.asarray(t), np.asarray(scores)
    n = len(y)
    q, qini = qini_curve(y, t, scores)
    x_sk, y_sk = sk_qini_curve(y, scores, t)
    max_diff = float(np.max(np.abs(qini[x_sk] - y_sk)))
    area_sk = float(np.trapezoid(y_sk, x_sk) - 0.5 * x_sk[-1] * y_sk[-1])
    collapsed = auuc_tie_collapsed(y, t, scores)
    x_p, y_p = sk_perfect(y, t)
    perfect_area = float(np.trapezoid(y_p, x_p) - 0.5 * x_p[-1] * y_p[-1])
    return {
        "max_abs_qini_diff": max_diff,
        "abs_auuc_diff_row": abs(auuc_from_curve(q, qini) - area_sk / n**2),
        "abs_auuc_diff_collapsed": abs(collapsed - area_sk / n**2),
        "abs_qini_auc_score_diff": abs(collapsed * n**2 / perfect_area - sk_qini_auc(y, scores, t)),
        "n_rows": float(n),
        "n_distinct_scores": float(len(np.unique(scores))),
    }
