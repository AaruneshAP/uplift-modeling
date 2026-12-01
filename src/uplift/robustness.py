"""Phase 5 robustness checks: seed stability, per-arm splits, and decile uplift."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from uplift.baselines import fit_response_model, score_response
from uplift.bootstrap import BOOT_SEED, N_BOOT, BootstrapResult, bootstrap_metrics
from uplift.checks import diff_in_proportions_ci
from uplift.learners import dr_learner, make_features, s_learner, t_learner
from uplift.metrics import auuc, rank_order
from uplift.split import split_train_test

OUTCOME_TARGETS: tuple[str, ...] = ("conversion", "visit")
ATE_TARGETS: tuple[str, ...] = ("conversion", "visit", "spend")
SEED_MODELS: tuple[str, ...] = ("Response model", "S-learner", "T-learner", "DR-learner")
ARM_MODELS: tuple[str, ...] = ("Response model", "S-learner")
EMAIL_ARMS: tuple[str, ...] = ("Mens E-Mail", "Womens E-Mail")


def fit_and_score_model(
    model_name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
) -> np.ndarray:
    """Fit ``model_name`` on ``train`` and return test scores using fixed hyperparameters."""
    if model_name == "Response model":
        model, cols = fit_response_model(train, target)
        return score_response(model, cols, test).to_numpy()

    x_tr, x_te = make_features(train, test)
    t_tr = train["treatment"].to_numpy()
    y_tr = train[target].to_numpy()

    learners_map = {
        "S-learner": s_learner,
        "T-learner": t_learner,
        "DR-learner": dr_learner,
    }
    if model_name not in learners_map:
        raise ValueError(f"Unsupported model name: {model_name}")
    return np.asarray(learners_map[model_name](x_tr, t_tr, y_tr, x_te), dtype=float)


def compute_ate(y: np.ndarray | pd.Series, t: np.ndarray | pd.Series) -> float:
    """Compute test-set ATE (mean treated minus mean control)."""
    y_arr = np.asarray(y, dtype=float)
    t_arr = np.asarray(t, dtype=int)
    if (t_arr == 1).sum() == 0 or (t_arr == 0).sum() == 0:
        raise ValueError("Both treated and control rows are required to compute ATE")
    return float(y_arr[t_arr == 1].mean() - y_arr[t_arr == 0].mean())


def evaluate_single_seed(
    df: pd.DataFrame,
    seed: int,
    targets: Sequence[str] = OUTCOME_TARGETS,
    ate_targets: Sequence[str] = ATE_TARGETS,
    models: Sequence[str] = SEED_MODELS,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Run one 70/30 arm-stratified split for ``seed`` and return ATE and AUUC rows."""
    train, test = split_train_test(df, seed=int(seed))
    t_te = test["treatment"].to_numpy()

    ate_rows: list[dict[str, object]] = [
        {
            "seed": int(seed),
            "target": ate_target,
            "ate": compute_ate(test[ate_target].to_numpy(), t_te),
        }
        for ate_target in ate_targets
    ]

    auuc_rows: list[dict[str, object]] = []
    for target in targets:
        y_te = test[target].to_numpy()
        for model_name in models:
            scores = fit_and_score_model(model_name, train, test, target)
            auuc_rows.append(
                {
                    "seed": int(seed),
                    "target": target,
                    "model": model_name,
                    "auuc": float(auuc(y_te, t_te, scores)),
                }
            )
    return ate_rows, auuc_rows


def run_seed_stability(
    df: pd.DataFrame,
    seeds: Sequence[int] = tuple(range(10)),
    targets: Sequence[str] = OUTCOME_TARGETS,
    ate_targets: Sequence[str] = ATE_TARGETS,
    models: Sequence[str] = SEED_MODELS,
) -> dict[str, pd.DataFrame]:
    """Repeat the 70/30 arm-stratified split across ``seeds`` and record ATEs and AUUCs.

    Returns:
        Dictionary with keys ``per_seed_auuc``, ``per_seed_ate``, ``auuc_summary``,
        and ``ate_summary``.
    """
    auuc_rows: list[dict[str, object]] = []
    ate_rows: list[dict[str, object]] = []

    for seed in seeds:
        seed_ates, seed_auucs = evaluate_single_seed(
            df,
            seed=int(seed),
            targets=targets,
            ate_targets=ate_targets,
            models=models,
        )
        ate_rows.extend(seed_ates)
        auuc_rows.extend(seed_auucs)

    per_seed_auuc = pd.DataFrame(auuc_rows)
    per_seed_ate = pd.DataFrame(ate_rows)

    auuc_summary = summarize_seed_auuc(per_seed_auuc, models=models, targets=targets)
    ate_summary = summarize_seed_ate(per_seed_ate, ate_targets=ate_targets)

    return {
        "per_seed_auuc": per_seed_auuc,
        "per_seed_ate": per_seed_ate,
        "auuc_summary": auuc_summary,
        "ate_summary": ate_summary,
    }


def summarize_seed_ate(
    per_seed_ate: pd.DataFrame,
    ate_targets: Sequence[str] = ATE_TARGETS,
) -> pd.DataFrame:
    """Summarize test ATE mean, SD, min, and max across split seeds."""
    rows: list[dict[str, object]] = []
    for target in ate_targets:
        vals = per_seed_ate.loc[per_seed_ate["target"] == target, "ate"].to_numpy(dtype=float)
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rows.append(
            {
                "target": target,
                "n_seeds": int(len(vals)),
                "mean": float(np.mean(vals)),
                "sd": sd,
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            }
        )
    return pd.DataFrame(rows)


def summarize_seed_auuc(
    per_seed_auuc: pd.DataFrame,
    models: Sequence[str] = SEED_MODELS,
    targets: Sequence[str] = OUTCOME_TARGETS,
    baseline_model: str = "Response model",
) -> pd.DataFrame:
    """Summarize AUUC mean, SD, min, max, and seed win counts across split seeds."""
    rows: list[dict[str, object]] = []
    for target in targets:
        sub_t = per_seed_auuc.loc[per_seed_auuc["target"] == target]
        base_by_seed = sub_t.loc[sub_t["model"] == baseline_model].set_index("seed")["auuc"]

        for model_name in models:
            sub_m = sub_t.loc[sub_t["model"] == model_name].set_index("seed")["auuc"]
            vals = sub_m.to_numpy(dtype=float)
            sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            n_gt_zero = int((vals > 0.0).sum())
            if model_name == baseline_model or base_by_seed.empty:
                n_gt_resp: int | None = None
            else:
                aligned = sub_m.reindex(base_by_seed.index)
                n_gt_resp = int((aligned > base_by_seed).sum())
            rows.append(
                {
                    "target": target,
                    "model": model_name,
                    "n_seeds": int(len(vals)),
                    "mean": float(np.mean(vals)),
                    "sd": sd,
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "n_gt_zero": n_gt_zero,
                    "n_gt_response": n_gt_resp,
                }
            )
    return pd.DataFrame(rows)


def filter_arm_subset(
    df: pd.DataFrame,
    treated_arm: str,
    control_arm: str = "No E-Mail",
) -> pd.DataFrame:
    """Keep only ``treated_arm`` and ``control_arm`` and set binary ``treatment``."""
    if treated_arm == control_arm:
        raise ValueError("treated_arm and control_arm must be distinct")

    arm_str = df["arm"].astype(str)
    mask = arm_str.isin([treated_arm, control_arm])
    filtered = df.loc[mask].copy()
    filtered["arm"] = pd.Categorical(
        filtered["arm"].astype(str),
        categories=[treated_arm, control_arm],
        ordered=False,
    )
    filtered["treatment"] = (filtered["arm"].astype(str) == treated_arm).astype("int64")
    return filtered


def run_arm_analysis(
    train: pd.DataFrame,
    test: pd.DataFrame,
    arms: Sequence[str] = EMAIL_ARMS,
    targets: Sequence[str] = OUTCOME_TARGETS,
    models: Sequence[str] = ARM_MODELS,
    n_boot: int = N_BOOT,
    boot_seed: int = BOOT_SEED,
) -> tuple[pd.DataFrame, dict[tuple[str, str, str], BootstrapResult]]:
    """Run separate Mens-vs-control and Womens-vs-control fits with Phase 2 bootstrap."""
    rows: list[dict[str, object]] = []
    boot_results: dict[tuple[str, str, str], BootstrapResult] = {}

    for treated_arm in arms:
        tr_sub = filter_arm_subset(train, treated_arm)
        te_sub = filter_arm_subset(test, treated_arm)
        t_te = te_sub["treatment"].to_numpy()
        arms_te = te_sub["arm"].astype(str).to_numpy()

        for target in targets:
            y_te = te_sub[target].to_numpy()
            for model_name in models:
                scores = fit_and_score_model(model_name, tr_sub, te_sub, target)
                boot = bootstrap_metrics(
                    y=y_te,
                    t=t_te,
                    scores=scores,
                    arms=arms_te,
                    n_boot=n_boot,
                    seed=boot_seed,
                )
                boot_results[(treated_arm, target, model_name)] = boot
                auuc_lo, auuc_hi = boot.ci("auuc")
                ate_lo, ate_hi = boot.ci("ate")
                rows.append(
                    {
                        "arm": treated_arm,
                        "target": target,
                        "model": model_name,
                        "n_train": int(len(tr_sub)),
                        "n_test": int(len(te_sub)),
                        "auuc": boot.point["auuc"],
                        "auuc_ci_low": auuc_lo,
                        "auuc_ci_high": auuc_hi,
                        "ate": boot.point["ate"],
                        "ate_ci_low": ate_lo,
                        "ate_ci_high": ate_hi,
                    }
                )

    return pd.DataFrame(rows), boot_results


def compute_decile_uplift(
    y: np.ndarray | pd.Series,
    t: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    n_bins: int = 10,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Bin rows by descending score into ``n_bins`` equal-size deciles and compute uplift.

    Decile 1 holds the highest predicted scores. Confidence intervals use the Wald
    interval for the difference of two independent proportions.
    """
    y_arr = np.asarray(y, dtype=int)
    t_arr = np.asarray(t, dtype=int)
    s_arr = np.asarray(scores, dtype=float)
    if len(y_arr) < n_bins:
        raise ValueError(f"Need at least {n_bins} rows to form {n_bins} bins, got {len(y_arr)}")
    if not (len(y_arr) == len(t_arr) == len(s_arr)):
        raise ValueError("y, t, and scores must have equal length")

    order = rank_order(s_arr)
    bins = np.array_split(order, n_bins)

    rows: list[dict[str, object]] = []
    for idx, bin_indices in enumerate(bins, start=1):
        y_bin = y_arr[bin_indices]
        t_bin = t_arr[bin_indices]
        s_bin = s_arr[bin_indices]

        trt_mask = t_bin == 1
        ctrl_mask = t_bin == 0
        n_trt = int(trt_mask.sum())
        n_ctrl = int(ctrl_mask.sum())
        k_trt = int(y_bin[trt_mask].sum()) if n_trt > 0 else 0
        k_ctrl = int(y_bin[ctrl_mask].sum()) if n_ctrl > 0 else 0

        if n_trt > 0 and n_ctrl > 0:
            treated_rate = k_trt / n_trt
            control_rate = k_ctrl / n_ctrl
            uplift, ci_low, ci_high = diff_in_proportions_ci(
                k_trt, n_trt, k_ctrl, n_ctrl, alpha=alpha
            )
            missing_group = False
        else:
            treated_rate = (k_trt / n_trt) if n_trt > 0 else float("nan")
            control_rate = (k_ctrl / n_ctrl) if n_ctrl > 0 else float("nan")
            uplift, ci_low, ci_high = float("nan"), float("nan"), float("nan")
            missing_group = True

        rows.append(
            {
                "decile": idx,
                "n": int(len(bin_indices)),
                "n_treated": n_trt,
                "n_control": n_ctrl,
                "score_min": float(s_bin.min()),
                "score_max": float(s_bin.max()),
                "treated_rate": float(treated_rate),
                "control_rate": float(control_rate),
                "uplift": float(uplift),
                "ci_low": float(ci_low),
                "ci_high": float(ci_high),
                "missing_group": missing_group,
            }
        )

    return pd.DataFrame(rows)
