"""Export strictly aggregated demo assets for the Streamlit app under app/assets/."""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from uplift.bootstrap import BAND_GRID, bootstrap_metrics
from uplift.config import load_config
from uplift.data import load_hillstrom
from uplift.decision import (
    BASE_COST,
    BASE_MARGIN,
    MODEL_NAMES,
    RESPONSE,
    LabeledScores,
    bootstrap_profits,
    choose_k,
    cross_fit_scores,
    fit_and_score,
    model_fit_score,
    n_in_prefix,
    percentile_ci,
    ranked_prefix,
)
from uplift.learners import make_features
from uplift.metrics import qini_curve
from uplift.split import split_train_test

TARGETS: tuple[str, ...] = ("conversion", "visit")
MAX_ASSET_ROWS: int = 2000

# Forbidden column names that could indicate customer-level or raw Hillstrom data.
FORBIDDEN_COL_NAMES: frozenset[str] = frozenset(
    {
        "customer_id",
        "id",
        "row_id",
        "recency",
        "history",
        "history_segment",
        "mens",
        "womens",
        "zip_code",
        "newbie",
        "channel",
        "segment",
        "arm",
        "treatment",
        "visit",
        "conversion",
        "spend",
    }
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Export aggregate demo assets for Streamlit app.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache/phase4_scores.npz"))
    parser.add_argument("--phase4-report", type=Path, default=Path("reports/phase4/summary.md"))
    parser.add_argument("--phase5-report", type=Path, default=Path("reports/phase5/robustness.md"))
    parser.add_argument("--out-dir", type=Path, default=Path("app/assets"))
    return parser.parse_args()


def load_or_compute_conversion_scores(
    train: pd.DataFrame,
    test: pd.DataFrame,
    x_tr: pd.DataFrame,
    x_te: pd.DataFrame,
    cache_path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Reuse Phase 4 cached conversion scores if present, else refit identically."""
    if cache_path.exists():
        z = np.load(cache_path)
        expected = {f"oof::{m}" for m in MODEL_NAMES} | {f"test::{m}" for m in MODEL_NAMES}
        if expected.issubset(set(z.files)):
            print(f"Loaded conversion scores from cache: {cache_path}")
            return (
                {m: z[f"oof::{m}"] for m in MODEL_NAMES},
                {m: z[f"test::{m}"] for m in MODEL_NAMES},
            )

    print("Phase 4 cache missing or incomplete; refitting conversion models with Phase 4 settings.")
    arms_tr = train["arm"].astype(str).to_numpy()
    oof: dict[str, np.ndarray] = {}
    test_scores: dict[str, np.ndarray] = {}
    for name in MODEL_NAMES:
        oof[name], _ = cross_fit_scores(model_fit_score(name, train, x_tr), arms_tr)
        test_scores[name] = fit_and_score(name, train, x_tr, test, x_te, target="conversion")
    return oof, test_scores


def assert_aggregate_table(df: pd.DataFrame, name: str) -> None:
    """Fail if any exported table could leak customer-level rows or raw features."""
    if len(df) > MAX_ASSET_ROWS:
        raise ValueError(f"{name} has {len(df)} rows, exceeding MAX_ASSET_ROWS={MAX_ASSET_ROWS}")
    for col in df.columns:
        low = str(col).strip().lower()
        if low in FORBIDDEN_COL_NAMES or low.endswith("_id") or low.startswith("zip_code_"):
            raise ValueError(f"Forbidden customer/raw-feature column in {name}: {col!r}")


def build_qini_curves_table(
    y_by_target: dict[str, np.ndarray],
    t_test: np.ndarray,
    scores_by_target: dict[str, dict[str, np.ndarray]],
) -> pd.DataFrame:
    """Build 101-point Qini curves for both targets and all six models."""
    rows: list[dict[str, object]] = []
    for target in TARGETS:
        y = y_by_target[target]
        for model in MODEL_NAMES:
            _, qini_full = qini_curve(y, t_test, scores_by_target[target][model])
            n = len(qini_full) - 1
            idx = np.round(BAND_GRID * n).astype(int)
            qini_grid = qini_full[idx]
            for q_val, qini_val in zip(BAND_GRID, qini_grid, strict=True):
                rows.append(
                    {
                        "target": target,
                        "model": model,
                        "q": round(float(q_val), 2),
                        "qini": float(qini_val),
                    }
                )
    df = pd.DataFrame(rows)
    assert_aggregate_table(df, "qini_curves.csv")
    return df


def build_profit_inputs_table(
    spend_test: np.ndarray,
    t_test: np.ndarray,
    conversion_test_scores: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Build cumulative treated/control counts and spend sums over k_pct=1..100 per model."""
    rows: list[dict[str, object]] = []
    for model in MODEL_NAMES:
        prefix = ranked_prefix(spend_test, t_test, conversion_test_scores[model])
        for k_pct in range(1, 101):
            m = n_in_prefix(k_pct / 100.0, prefix.n)
            rows.append(
                {
                    "model": model,
                    "k_pct": k_pct,
                    "n_targeted": int(m),
                    "n_treated": int(prefix.n_t[m - 1]),
                    "n_control": int(prefix.n_c[m - 1]),
                    "spend_treated_sum": float(prefix.s_t[m - 1]),
                    "spend_control_sum": float(prefix.s_c[m - 1]),
                }
            )
    df = pd.DataFrame(rows)
    assert_aggregate_table(df, "profit_inputs.csv")
    return df


def parse_phase5_seed_ate_ranges(robustness_md: Path) -> dict[str, dict[str, float | int]]:
    """Parse seed 0..9 ATE ranges from reports/phase5/robustness.md."""
    text = robustness_md.read_text(encoding="utf-8")
    section_match = re.search(
        r"### Test ATE Across Seeds\s+(.*?)(?:\n### |\Z)", text, flags=re.DOTALL
    )
    if not section_match:
        raise ValueError(f"Could not find '### Test ATE Across Seeds' in {robustness_md}")

    ranges: dict[str, dict[str, float | int]] = {}
    for line in section_match.group(1).splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) != 6 or parts[0] in {"Target", "---"}:
            continue
        target, seeds, mean, sd, mn, mx = parts
        ranges[target] = {
            "seeds": int(seeds),
            "mean": float(mean),
            "sd": float(sd),
            "min": float(mn),
            "max": float(mx),
        }

    if set(ranges.keys()) != {"conversion", "visit", "spend"}:
        raise ValueError(f"Unexpected targets parsed from {robustness_md}: {sorted(ranges.keys())}")
    return ranges


def verify_against_phase4_report(
    phase4_md: Path,
    target_all_profit: float,
    s_profit: float,
    r_profit: float,
) -> None:
    """Cross-check computed base-case profits against reports/phase4/summary.md."""
    text = phase4_md.read_text(encoding="utf-8")
    patterns = {
        "Target all": (
            r"\|\s*Target all\s*\|\s*100%\s*\|\s*[\d.]+\s*\|\s*([\d.-]+)\s*\[",
            target_all_profit,
        ),
        "S-learner": (
            r"\|\s*\*\*S-learner \(headline\)\*\*\s*\|\s*97%\s*\|\s*[\d.]+\s*\|\s*([\d.-]+)\s*\[",
            s_profit,
        ),
        "Response model": (
            r"\|\s*Response model\s*\|\s*96%\s*\|\s*[\d.]+\s*\|\s*([\d.-]+)\s*\[",
            r_profit,
        ),
    }
    for label, (pat, computed) in patterns.items():
        m = re.search(pat, text)
        if not m:
            raise ValueError(f"Could not find {label!r} base-case row in {phase4_md}")
        reported = float(m.group(1))
        if abs(computed - reported) > 0.05:
            raise AssertionError(
                f"Phase 4 mismatch for {label}: computed={computed:.4f}, report={reported:.4f}"
            )


def build_headline(
    train: pd.DataFrame,
    test: pd.DataFrame,
    oof_conv: dict[str, np.ndarray],
    test_scores_by_target: dict[str, dict[str, np.ndarray]],
    phase4_report: Path,
    phase5_report: Path,
) -> dict[str, object]:
    """Compute and assemble headline.json strictly from Phase 3/4/5 computations & reports."""
    y_spend_tr = train["spend"].to_numpy()
    t_tr = train["treatment"].to_numpy()
    y_spend_te = test["spend"].to_numpy()
    t_te = test["treatment"].to_numpy()
    arms_te = test["arm"].astype(str).to_numpy()

    # Conversion & visit ATE + AUUC CIs via Phase 2/3 bootstrap_metrics
    auuc_summary: dict[str, dict[str, dict[str, float]]] = {}
    ate_summary: dict[str, dict[str, float]] = {}
    for target in TARGETS:
        y_te = test[target].to_numpy()
        auuc_summary[target] = {}
        for model in MODEL_NAMES:
            res = bootstrap_metrics(y_te, t_te, test_scores_by_target[target][model], arms_te)
            lo_a, hi_a = res.ci("auuc")
            auuc_summary[target][model] = {
                "auuc": float(res.point["auuc"]),
                "ci_low": lo_a,
                "ci_high": hi_a,
            }
            if target not in ate_summary:
                lo_e, hi_e = res.ci("ate")
                ate_summary[target] = {
                    "ate": float(res.point["ate"]),
                    "ci_low": lo_e,
                    "ci_high": hi_e,
                }

    # Train-chosen k* and test profits via Phase 4 decision pipeline
    s_choice = choose_k(
        LabeledScores(oof_conv["S-learner"], y_spend_tr, t_tr, split="train"),
        BASE_MARGIN,
        BASE_COST,
    )
    r_choice = choose_k(
        LabeledScores(oof_conv[RESPONSE], y_spend_tr, t_tr, split="train"),
        BASE_MARGIN,
        BASE_COST,
    )

    requests = [
        ("target_all", RESPONSE, 1.0, BASE_MARGIN, BASE_COST),
        ("s_learner", "S-learner", s_choice.k_star, BASE_MARGIN, BASE_COST),
        ("response_model", RESPONSE, r_choice.k_star, BASE_MARGIN, BASE_COST),
    ]
    pts, draws, spend_ate_draws = bootstrap_profits(
        y_spend_te, t_te, arms_te, test_scores_by_target["conversion"], requests
    )

    spend_ate = float(y_spend_te[t_te == 1].mean() - y_spend_te[t_te == 0].mean())
    spend_lo, spend_hi = percentile_ci(spend_ate_draws)
    ate_summary["spend"] = {
        "ate": spend_ate,
        "ci_low": spend_lo,
        "ci_high": spend_hi,
    }

    verify_against_phase4_report(
        phase4_report,
        pts["target_all"],
        pts["s_learner"],
        pts["response_model"],
    )

    all_lo, all_hi = percentile_ci(draws["target_all"])
    s_lo, s_hi = percentile_ci(draws["s_learner"])
    r_lo, r_hi = percentile_ci(draws["response_model"])
    s_diff_lo, s_diff_hi = percentile_ci(draws["s_learner"] - draws["target_all"])
    r_diff_lo, r_diff_hi = percentile_ci(draws["response_model"] - draws["target_all"])

    return {
        "test_n": int(len(test)),
        "test_ate": ate_summary,
        "assumptions": {
            "margin": float(BASE_MARGIN),
            "cost_per_contact": float(BASE_COST),
        },
        "base_case": {
            "target_all": {
                "k_pct": 100,
                "test_profit_per_1000": float(pts["target_all"]),
                "ci_low": all_lo,
                "ci_high": all_hi,
            },
            "s_learner": {
                "k_star": float(s_choice.k_star),
                "k_star_pct": int(round(s_choice.k_star * 100)),
                "test_profit_per_1000": float(pts["s_learner"]),
                "ci_low": s_lo,
                "ci_high": s_hi,
                "diff_vs_target_all": float(pts["s_learner"] - pts["target_all"]),
                "diff_vs_target_all_ci_low": s_diff_lo,
                "diff_vs_target_all_ci_high": s_diff_hi,
            },
            "response_model": {
                "k_star": float(r_choice.k_star),
                "k_star_pct": int(round(r_choice.k_star * 100)),
                "test_profit_per_1000": float(pts["response_model"]),
                "ci_low": r_lo,
                "ci_high": r_hi,
                "diff_vs_target_all": float(pts["response_model"] - pts["target_all"]),
                "diff_vs_target_all_ci_low": r_diff_lo,
                "diff_vs_target_all_ci_high": r_diff_hi,
            },
        },
        "auuc": auuc_summary,
        "seed_0_9_ate_ranges": parse_phase5_seed_ate_ranges(phase5_report),
    }


def main() -> None:
    """Export all three aggregate demo assets to app/assets/."""
    warnings.filterwarnings("ignore")
    args = parse_args()
    config = load_config(args.config)
    df = load_hillstrom(config.raw_data_path, verbose=False)
    train, test = split_train_test(df)
    x_tr, x_te = make_features(train, test)

    oof_conv, test_conv = load_or_compute_conversion_scores(train, test, x_tr, x_te, args.cache)
    print("Scoring visit models on test set (Phase 3 settings)...")
    test_visit = {
        name: fit_and_score(name, train, x_tr, test, x_te, target="visit") for name in MODEL_NAMES
    }

    scores_by_target = {
        "conversion": test_conv,
        "visit": test_visit,
    }
    y_by_target = {
        "conversion": test["conversion"].to_numpy(),
        "visit": test["visit"].to_numpy(),
    }
    t_test = test["treatment"].to_numpy()
    spend_test = test["spend"].to_numpy()

    qini_df = build_qini_curves_table(y_by_target, t_test, scores_by_target)
    profit_df = build_profit_inputs_table(spend_test, t_test, test_conv)
    headline = build_headline(
        train, test, oof_conv, scores_by_target, args.phase4_report, args.phase5_report
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    qini_path = args.out_dir / "qini_curves.csv"
    profit_path = args.out_dir / "profit_inputs.csv"
    headline_path = args.out_dir / "headline.json"

    qini_df.to_csv(qini_path, index=False)
    profit_df.to_csv(profit_path, index=False)
    headline_path.write_text(json.dumps(headline, indent=2) + "\n", encoding="utf-8")

    # Re-read exported CSVs and re-assert aggregate guarantees.
    for path in (qini_path, profit_path):
        reloaded = pd.read_csv(path)
        assert_aggregate_table(reloaded, path.name)
        print(f"Wrote {path} ({len(reloaded)} rows, {path.stat().st_size} bytes)")
    print(f"Wrote {headline_path} ({headline_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
