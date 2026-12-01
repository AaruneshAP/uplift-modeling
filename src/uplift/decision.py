"""Turn model scores into a targeting decision and estimate its incremental profit.

Revenue is the observed ``spend`` column (dollars). Two inputs are ASSUMPTIONS and are never
estimated from data: ``margin`` (fraction of spend that is profit) and ``cost`` (dollars per
contact). Treatment is intent-to-treat: any email = 1, No E-Mail = 0.

Policy: contact the top fraction k of customers ranked by score; everyone else gets nothing.
Estimated incremental profit of contacting a set S (versus contacting nobody in S):

    n_S * (margin * (mean spend of treated rows in S - mean spend of control rows in S) - cost)

The treated/control difference in means is valid because assignment was randomized. This is
not the Qini quantity from ``metrics.py`` (that scales controls to the treated count, ``N_t``);
here the effect is per customer and is scaled by ``n_S``, so a prefix-sum helper is used and
only ``rank_order`` is reused from ``metrics``.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from uplift.baselines import fit_response_model, score_response
from uplift.bootstrap import BOOT_SEED, N_BOOT, stratified_indices
from uplift.learners import LEARNERS
from uplift.metrics import rank_order

BASE_MARGIN: float = 0.5  # ASSUMPTION: fraction of spend that is profit
BASE_COST: float = 0.05  # ASSUMPTION: dollars per contact
MARGINS: tuple[float, ...] = (0.3, 0.5, 0.8)  # ASSUMPTION grid
COSTS: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25, 0.50)  # ASSUMPTION grid, dollars
FRACTIONS: np.ndarray = np.arange(1, 101) / 100.0
N_FOLDS: int = 5
CV_SEED: int = 42
RESPONSE: str = "Response model"
MODEL_NAMES: tuple[str, ...] = (RESPONSE, *LEARNERS)


def n_in_prefix(k: float, n: int) -> int:
    """Number of rows in the top fraction ``k`` of ``n`` rows (floor, float-safe)."""
    return int(np.floor(k * n + 1e-9))


class RankedPrefix:
    """Cumulative treated/control spend sums over rows already ranked best-first."""

    def __init__(self, y_ranked: np.ndarray, t_ranked: np.ndarray) -> None:
        y = np.asarray(y_ranked, dtype=float)
        t = np.asarray(t_ranked, dtype=float)
        self.n = len(y)
        self.n_t = np.cumsum(t)
        self.n_c = np.cumsum(1.0 - t)
        self.s_t = np.cumsum(y * t)
        self.s_c = np.cumsum(y * (1.0 - t))

    def effect(self, m: int) -> float:
        """Treated minus control mean spend in the top ``m`` rows; NaN if either arm is empty."""
        if m < 1 or self.n_t[m - 1] == 0 or self.n_c[m - 1] == 0:
            return float("nan")
        return float(self.s_t[m - 1] / self.n_t[m - 1] - self.s_c[m - 1] / self.n_c[m - 1])

    def profit(self, m: int, margin: float, cost: float) -> float:
        """Incremental profit (dollars) of contacting the top ``m`` rows; NaN if undefined."""
        if m == 0:
            return 0.0
        return m * (margin * self.effect(m) - cost)


def ranked_prefix(
    spend: np.ndarray, treatment: np.ndarray, scores: np.ndarray, idx: np.ndarray | None = None
) -> RankedPrefix:
    """Rank rows (optionally a resample ``idx``) by score descending and build prefix sums."""
    spend, treatment, scores = map(np.asarray, (spend, treatment, scores))
    idx = np.arange(len(spend)) if idx is None else idx
    order = idx[rank_order(scores[idx])]
    return RankedPrefix(spend[order], treatment[order])


def incremental_profit(
    spend: np.ndarray, treatment: np.ndarray, margin: float, cost: float
) -> float:
    """Estimated incremental profit of contacting exactly the given rows (dollars).

    ``n_S * (margin * (mean spend treated - mean spend control) - cost)``; NaN when the set has
    no treated or no control rows.
    """
    spend = np.asarray(spend, dtype=float)
    t = np.asarray(treatment)
    if (t == 1).sum() == 0 or (t == 0).sum() == 0:
        return float("nan")
    diff = spend[t == 1].mean() - spend[t == 0].mean()
    return float(len(spend) * (margin * diff - cost))


def profit_per_1000(profit: float, n_total: int) -> float:
    """Convert dollars of profit over ``n_total`` customers to dollars per 1,000 customers."""
    return profit / n_total * 1000.0


def profit_curve(
    spend: np.ndarray,
    treatment: np.ndarray,
    scores: np.ndarray,
    margin: float,
    cost: float,
    fractions: np.ndarray = FRACTIONS,
) -> np.ndarray:
    """Profit per 1,000 customers (vs contacting no one) at each top-fraction ``k``.

    NaN where the top-k set lacks treated or control rows.
    """
    prefix = ranked_prefix(spend, treatment, scores)
    n = prefix.n
    return np.array(
        [profit_per_1000(prefix.profit(n_in_prefix(k, n), margin, cost), n) for k in fractions]
    )


@dataclass(frozen=True)
class LabeledScores:
    """Scores with labels, tagged with the split they come from.

    ``choose_k`` accepts only ``split == "train"`` (scores must be out-of-fold).
    """

    scores: np.ndarray
    spend: np.ndarray
    treatment: np.ndarray
    split: str


@dataclass(frozen=True)
class KChoice:
    """Result of the train-only fraction search."""

    k_star: float  # 0.0 means contact no one
    curve: np.ndarray  # train profit per 1,000 on FRACTIONS
    profit_at_k_star: float


def choose_k(
    data: LabeledScores,
    margin: float,
    cost: float,
    fractions: np.ndarray = FRACTIONS,
) -> KChoice:
    """Choose the contact fraction that maximises estimated profit on TRAIN data.

    Takes only train-split out-of-fold data (a ``LabeledScores`` tagged ``"train"``); anything
    else raises ``ValueError``. ``k_star`` is the argmax of the profit curve, or 0 when no
    fraction has strictly positive estimated profit.
    """
    if data.split != "train":
        raise ValueError(f"choose_k accepts only train data, got split={data.split!r}")
    curve = profit_curve(data.spend, data.treatment, data.scores, margin, cost, fractions)
    if np.all(np.isnan(curve)) or np.nanmax(curve) <= 0.0:
        return KChoice(0.0, curve, 0.0)
    i = int(np.nanargmax(curve))
    return KChoice(float(fractions[i]), curve, float(curve[i]))


# ---------------------------------------------------------------------------------------------
# Out-of-fold scores
# ---------------------------------------------------------------------------------------------

FitScore = Callable[[np.ndarray, np.ndarray], np.ndarray]


def cross_fit_scores(
    fit_score: FitScore,
    arms: np.ndarray,
    n_folds: int = N_FOLDS,
    seed: int = CV_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold scores by arm-stratified K-fold cross-fitting.

    ``fit_score(train_positions, held_out_positions)`` must fit on the first and return scores
    for the second. Every row is held out exactly once.

    Returns:
        ``(oof_scores, fold_id)``, both aligned to ``arms``.
    """
    arms = np.asarray(arms)
    oof = np.full(len(arms), np.nan)
    fold_id = np.full(len(arms), -1, dtype=int)
    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f, (tr, te) in enumerate(splitter.split(np.zeros(len(arms)), arms)):
        oof[te] = np.asarray(fit_score(tr, te), dtype=float)
        fold_id[te] = f
    return oof, fold_id


def fit_and_score(
    name: str,
    train: pd.DataFrame,
    x_train: pd.DataFrame,
    test: pd.DataFrame,
    x_test: pd.DataFrame,
    target: str = "conversion",
) -> np.ndarray:
    """Fit one model on ``train`` (conversion target) and score ``test``.

    ``name`` is ``RESPONSE`` or a key of ``learners.LEARNERS``; hyperparameters are those of
    Phase 2 and Phase 3.
    """
    if name == RESPONSE:
        model, cols = fit_response_model(train, target)
        return score_response(model, cols, test).to_numpy()
    fn = LEARNERS[name]
    return np.asarray(
        fn(x_train, train["treatment"].to_numpy(), train[target].to_numpy(), x_test), dtype=float
    )


def model_fit_score(name: str, train: pd.DataFrame, x_train: pd.DataFrame) -> FitScore:
    """Adapter from ``fit_and_score`` to the ``cross_fit_scores`` callback (positional)."""

    def _fn(tr: np.ndarray, te: np.ndarray) -> np.ndarray:
        return fit_and_score(
            name, train.iloc[tr], x_train.iloc[tr], train.iloc[te], x_train.iloc[te]
        )

    return _fn


# ---------------------------------------------------------------------------------------------
# Bootstrap of test-set profit (scores fixed, arm-stratified)
# ---------------------------------------------------------------------------------------------

# A request is (key, model, k, margin, cost); k = 0 -> no contact, k = 1 -> target all.
Request = tuple[Hashable, str, float, float, float]


def bootstrap_profits(
    spend: np.ndarray,
    treatment: np.ndarray,
    arms: np.ndarray,
    scores: dict[str, np.ndarray],
    requests: Sequence[Request],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> tuple[dict[Hashable, float], dict[Hashable, np.ndarray], np.ndarray]:
    """Point estimates and bootstrap draws of profit per 1,000 for each request.

    Resamples are arm-stratified with replacement (same ``stratified_indices`` and seed as the
    earlier phases) and are shared by every request, so differences are paired. Scores are
    fixed; no model is refit.

    Returns:
        ``(points, draws, ate_draws)`` where ``ate_draws`` are bootstrap draws of the
        treated-minus-control mean spend difference on the full set.
    """
    spend, treatment, arms = map(np.asarray, (spend, treatment, arms))
    n = len(spend)
    models = sorted({r[1] for r in requests})

    def _eval(idx: np.ndarray) -> tuple[dict[Hashable, float], float]:
        prefixes = {m: ranked_prefix(spend, treatment, scores[m], idx) for m in models}
        out: dict[Hashable, float] = {}
        for key, model, k, margin, cost in requests:
            pre = prefixes[model]
            out[key] = profit_per_1000(pre.profit(n_in_prefix(k, pre.n), margin, cost), pre.n)
        any_pre = prefixes[models[0]]
        return out, any_pre.effect(any_pre.n)

    points, _ = _eval(np.arange(n))
    rng = np.random.default_rng(seed)
    draws: dict[Hashable, list[float]] = {r[0]: [] for r in requests}
    ate: list[float] = []
    for _ in range(n_boot):
        vals, eff = _eval(stratified_indices(arms, rng))
        for key, v in vals.items():
            draws[key].append(v)
        ate.append(eff)
    return points, {k: np.asarray(v) for k, v in draws.items()}, np.asarray(ate)


def percentile_ci(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of bootstrap draws."""
    a = (1 - level) / 2
    lo, hi = np.nanpercentile(draws, [100 * a, 100 * (1 - a)])
    return float(lo), float(hi)
