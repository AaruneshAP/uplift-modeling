"""Arm-stratified bootstrap of the test set for uplift metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from uplift.metrics import (
    K_FRACTIONS,
    auuc_from_curve,
    qini_from_ranked,
    rank_order,
    uplift_at_k_ranked,
)

N_BOOT: int = 500
BOOT_SEED: int = 42
BAND_GRID: np.ndarray = np.linspace(0.0, 1.0, 101)


@dataclass
class BootstrapResult:
    """Bootstrap draws for one (outcome, score) pair."""

    point: dict[str, float]
    draws: dict[str, np.ndarray]
    curve_draws: np.ndarray  # (n_boot, len(BAND_GRID)) Qini values on BAND_GRID

    def ci(self, name: str, level: float = 0.95) -> tuple[float, float]:
        """Percentile interval for a metric."""
        a = (1 - level) / 2
        lo, hi = np.nanpercentile(self.draws[name], [100 * a, 100 * (1 - a)])
        return float(lo), float(hi)

    def mc_se_mean(self, name: str) -> float:
        """Monte Carlo SE of the bootstrap mean: sd / sqrt(B)."""
        d = self.draws[name]
        d = d[~np.isnan(d)]
        return float(d.std(ddof=1) / np.sqrt(len(d)))

    def mc_se_endpoint(self, name: str, p: float) -> float:
        """Approximate MC SE of the p-quantile (CI endpoint).

        Uses sqrt(p(1-p)/B) / f(x_p) with f a normal density fitted to the draws.
        """
        d = self.draws[name]
        d = d[~np.isnan(d)]
        mu, sd = d.mean(), d.std(ddof=1)
        x_p = np.percentile(d, 100 * p)
        dens = np.exp(-0.5 * ((x_p - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        return float(np.sqrt(p * (1 - p) / len(d)) / dens)


def stratified_indices(arms: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One bootstrap resample of row positions, drawn with replacement within each arm."""
    parts = []
    for arm in np.unique(arms):
        idx = np.flatnonzero(arms == arm)
        parts.append(rng.choice(idx, size=len(idx), replace=True))
    return np.concatenate(parts)


def bootstrap_metrics(
    y: np.ndarray,
    t: np.ndarray,
    scores: np.ndarray,
    arms: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> BootstrapResult:
    """Bootstrap AUUC, uplift@k and target-all Qini on the test set.

    Resamples rows with replacement within each arm (scores are fixed; the model is not
    refit). The same seed yields the same resample indices for every outcome.
    """
    y, t, scores, arms = map(np.asarray, (y, t, scores, arms))

    def _one(idx: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
        order = idx[rank_order(scores[idx])]
        yr, tr = y[order], t[order]
        qini = qini_from_ranked(yr, tr)
        n = len(qini) - 1
        q = np.arange(n + 1) / n
        vals = {
            "auuc": auuc_from_curve(q, qini),
            "target_all_qini": float(qini[-1]),
            "ate": float(yr[tr == 1].mean() - yr[tr == 0].mean()),
        }
        for k in K_FRACTIONS:
            vals[f"uplift@{round(k * 100)}"] = uplift_at_k_ranked(yr, tr, k)
        grid = qini[np.round(BAND_GRID * n).astype(int)]
        return vals, grid

    point, _ = _one(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {k: [] for k in point}
    curves = []
    for _i in range(n_boot):
        vals, grid = _one(stratified_indices(arms, rng))
        for k, v in vals.items():
            draws[k].append(v)
        curves.append(grid)
    return BootstrapResult(
        point=point,
        draws={k: np.asarray(v) for k, v in draws.items()},
        curve_draws=np.vstack(curves),
    )
