"""Phase 5b: SHAP explanations of S- and T-learner CATEs, checked against raw randomized data."""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")  # silence shap progress bars (read at import)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr

from uplift.config import load_config
from uplift.data import load_hillstrom
from uplift.explain import (
    ADDITIVITY_TOL,
    N_BACKGROUND,
    N_EXPLAIN,
    RAW_FEATURES,
    SHAP_SEED,
    CateShap,
    apply_bins,
    bin_labels,
    compare_extremes,
    fit_s_model,
    fit_t_models,
    group_columns,
    grouped_phi,
    make_bins,
    mean_by_group,
    rank_by_mean_abs,
    s_cate_shap,
    sample_rows,
    subgroup_uplift,
    t_cate_shap,
)
from uplift.learners import make_features, s_learner, t_learner
from uplift.split import split_train_test

TARGETS: tuple[str, ...] = ("conversion", "visit")
TOP_K = 3
C_RAW, C_S, C_T = "#4c78a8", "#e45756", "#54a24b"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run Phase 5b explainability.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/phase5"))
    return parser.parse_args()


def setup_style() -> None:
    """Plain white matplotlib style matching earlier phases."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def md_table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Render a markdown table."""
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def plot_summary(res: dict, x_eval: pd.DataFrame, out: Path) -> None:
    """Beeswarm of S-learner CATE SHAP values, one panel per target."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, target in zip(axes, TARGETS, strict=True):
        s: CateShap = res[target]["S"]
        expl = shap.Explanation(
            values=s.phi.to_numpy(),
            base_values=np.full(len(s.phi), s.base),
            data=x_eval.to_numpy(),
            feature_names=list(x_eval.columns),
        )
        plt.sca(ax)
        shap.plots.beeswarm(expl, max_display=13, ax=ax, show=False, plot_size=None)
        ax.set_title(f"S-learner CATE SHAP: {target}")
        ax.set_xlabel("SHAP value (change in uplift, probability points)")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_dependence(res: dict, ranks: dict, sample: pd.DataFrame, out: Path) -> None:
    """Dependence plots of the top two features per target (grouped SHAP per raw feature)."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for r, target in enumerate(TARGETS):
        g = grouped_phi(res[target]["S"].phi)
        for c, feat in enumerate(ranks[target]["S_grouped"].index[:2]):
            ax = axes[r, c]
            vals = sample[feat]
            rng = np.random.default_rng(SHAP_SEED)
            if vals.dtype == object or str(vals.dtype) in ("string", "category"):
                cats = sorted(vals.astype(str).unique())
                pos = vals.astype(str).map({k: i for i, k in enumerate(cats)}).to_numpy()
                ax.scatter(
                    pos + rng.uniform(-0.2, 0.2, len(pos)), g[feat], s=5, alpha=0.35, color=C_S
                )
                ax.set_xticks(range(len(cats)), cats)
            else:
                jitter = rng.uniform(-0.15, 0.15, len(vals)) if vals.nunique() <= 12 else 0
                ax.scatter(vals.to_numpy() + jitter, g[feat], s=5, alpha=0.35, color=C_S)
            ax.axhline(0, color="#999999", lw=0.8)
            ax.set_title(f"{target}: {feat}")
            ax.set_xlabel(feat)
            ax.set_ylabel("CATE SHAP (probability points)")
    fig.suptitle("S-learner CATE SHAP dependence, top two features per target")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def subgroup_check(
    combined: pd.DataFrame,
    sample: pd.DataFrame,
    s_cate: np.ndarray,
    t_cate: np.ndarray,
    target: str,
    feat: str,
) -> dict:
    """Raw-data uplift per bin (train+test) next to model mean CATE per bin (test sample)."""
    edges = make_bins(combined[feat])
    comb_bin = apply_bins(combined[feat], edges)
    smp_bin = apply_bins(sample[feat], edges)
    labels = bin_labels(combined[feat], edges)
    raw = subgroup_uplift(combined, comb_bin, target).set_index("group").reindex(labels)
    raw["model_S"] = mean_by_group(s_cate, smp_bin).reindex(labels)
    raw["model_T"] = mean_by_group(t_cate, smp_bin).reindex(labels)
    raw["n_sample"] = smp_bin.value_counts().reindex(labels)
    cmp = compare_extremes(raw.reset_index())
    hi, lo = cmp["high_group"], cmp["low_group"]
    cmp["S_agrees"] = bool(raw.loc[hi, "model_S"] > raw.loc[lo, "model_S"])
    cmp["T_agrees"] = bool(raw.loc[hi, "model_T"] > raw.loc[lo, "model_T"])
    cmp["rho_S"] = float(spearmanr(raw["uplift"], raw["model_S"]).statistic)
    cmp["rho_T"] = float(spearmanr(raw["uplift"], raw["model_T"]).statistic)
    return {"table": raw, "cmp": cmp, "labels": labels, "feat": feat}


def plot_subgroups(checks: dict, out: Path) -> None:
    """Raw subgroup uplift with 95% CIs next to model mean CATE, per top feature."""
    fig, axes = plt.subplots(len(TARGETS), TOP_K, figsize=(5 * TOP_K, 8), squeeze=False)
    for r, target in enumerate(TARGETS):
        for c, chk in enumerate(checks[target]):
            ax, tab = axes[r, c], chk["table"]
            x = np.arange(len(tab))
            ax.errorbar(
                x - 0.08,
                tab["uplift"],
                yerr=[tab["uplift"] - tab["ci_low"], tab["ci_high"] - tab["uplift"]],
                fmt="o",
                color=C_RAW,
                capsize=3,
                label="Raw uplift (95% Wald CI)",
            )
            ax.plot(x + 0.08, tab["model_S"], "s", color=C_S, label="S-learner mean CATE")
            ax.plot(x + 0.16, tab["model_T"], "^", color=C_T, label="T-learner mean CATE")
            ax.axhline(0, color="#999999", lw=0.8)
            short = [s if len(s) < 16 else s[:15] + "…" for s in tab.index]
            ax.set_xticks(x, short, rotation=30, ha="right", fontsize=8)
            ax.set_title(f"{target}: {chk['feat']}")
            ax.set_ylabel("Uplift (probability points)")
            if r == 0 and c == 0:
                ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def build_report(res, ranks, spear, checks, meta) -> list[str]:
    """Assemble the markdown report from computed numbers."""
    L: list[str] = ["# Phase 5b: Explainability of the uplift scores", ""]
    L += [
        f"Fixed Phase 2 split (seed 42), intent-to-treat (any email vs No E-Mail). SHAP: "
        f'`shap.TreeExplainer`, `model_output="probability"`, '
        f'`feature_perturbation="interventional"`, shap {shap.__version__}; background '
        f"{N_BACKGROUND} train rows, explained sample {N_EXPLAIN} test rows "
        f"(both seed {SHAP_SEED}). "
        "The CATE is explained in probability space as SHAP(f(X,T=1)) - SHAP(f(X,T=0)), where "
        "the background's treatment column is set to 1 for the first term and 0 for the second "
        "(so the baseline difference is the mean CATE on the background, and the treatment "
        "column's own SHAP is 0). Features are the Phase 2 matrix (5 numeric + 3 zip_code + "
        "3 channel dummies); the raw-feature rankings sum the dummies of zip_code and channel "
        "(SHAP is additive, so summing is exact).",
        "",
        "**What SHAP means here.** SHAP describes what the model uses, not a causal effect of "
        "the features. A feature with a large mean |SHAP| is one the fitted model's CATE depends "
        "on; it "
        "does not mean changing that feature would change a customer's response to email. "
        "The raw-data comparison below is the check against the randomized experiment.",
        "",
        "**Caveat on conversion.** No conversion learner separated from random in Phase 3 "
        "(every learner's AUUC CI includes 0), and in the Phase 5a repeated splits the conversion "
        "AUUCs stay tiny (S-learner mean 0.00013, SD 0.00013) and beat the response model in at "
        "most 4/10 splits. Conversion SHAP patterns may therefore be noise.",
        "",
        "## Additivity check",
        "",
        f"Tolerance {ADDITIVITY_TOL:g}. For each explained row, "
        "baseline difference + sum of per-feature SHAP differences vs the model's predicted CATE:",
        "",
    ]
    rows = []
    for t in TARGETS:
        for k, name in (("S", "S-learner"), ("T", "T-learner")):
            c = res[t][k]
            rows.append(
                [
                    t,
                    name,
                    f"{c.base:+.6f}",
                    f"{c.max_error:.2e}",
                    str(c.n_nudged),
                    str(c.n_nudge_reverted),
                    f"{c.nudge_pred_diff:.0e}",
                    "PASS",
                ]
            )
    L += md_table(
        [
            "Target",
            "Learner",
            "Baseline difference",
            "Max abs error",
            "Tie entries nudged",
            "Nudges reverted",
            "Max prediction change from nudge",
            "Result",
        ],
        rows,
    )
    L += [
        "",
        "**Threshold-tie nudge.** Without any adjustment, 7 of the 3,000 sampled rows failed the "
        "1e-6 check (3 for the conversion T-learner, 4 for the visit T-learner; max error 3.4e-2); "
        "the S-learner had 0 failing rows. Every failing row had a feature value (`history`, e.g. "
        "184.73 against a LightGBM threshold of 184.73000000000005) sitting on a split threshold. "
        "Float32 rounding was ruled out as the cause (shap's inputs and thresholds are float64, "
        "and float32 rounding did not change the failing rows' predictions). Entries within 1e-9 "
        "(relative) of a threshold are therefore moved by 1e-6 (relative) to the side LightGBM "
        "already routes them, in both the explained rows and the background. A 1e-9 step did not "
        "fix the failing rows; 1e-6 did. A nudge is kept only if `predict_proba` is identical "
        "before and after (the table shows the max change, 0, and how many nudges were reverted). "
        "What this shows: shap routes values within about 1e-6 of a split threshold differently "
        "from LightGBM's `predict_proba`; I did not trace why. The SHAP values for those few rows "
        "are for inputs 1e-6 away from the originals, which the model scores identically.",
        "",
        f"The S-learner CATE reconstructed from the SHAP-fitted model matches "
        f"`learners.s_learner` on the sample (max abs diff {meta['s_match']:.1e}); the T-learner "
        f"matches `learners.t_learner` (max abs diff {meta['t_match']:.1e}).",
        "",
        "## Feature rankings (mean |SHAP| of the CATE, probability points)",
        "",
    ]
    for t in TARGETS:
        L += [f"### {t}", "", "Raw features (dummies summed):", ""]
        g_s, g_t = ranks[t]["S_grouped"], ranks[t]["T_grouped"]
        order = list(g_s.index)
        rows = [
            [
                str(i + 1),
                f,
                f"{g_s[f]:.5f}",
                str(list(g_t.index).index(f) + 1),
                f"{g_t[f]:.5f}",
            ]
            for i, f in enumerate(order)
        ]
        L += md_table(["S rank", "Feature", "S mean abs SHAP", "T rank", "T mean abs SHAP"], rows)
        L += [
            "",
            f"Spearman correlation of the two rankings (7 raw features, mean |SHAP|): "
            f"{spear[t]['grouped']:.3f}; on the 11 one-hot columns: {spear[t]['column']:.3f}.",
            "",
            "One-hot columns (S-learner / T-learner order):",
            "",
        ]
        c_s, c_t = ranks[t]["S_column"], ranks[t]["T_column"]
        rows = [
            [
                str(i + 1),
                f,
                f"{c_s[f]:.5f}",
                str(list(c_t.index).index(f) + 1),
                f"{c_t[f]:.5f}",
            ]
            for i, f in enumerate(c_s.index)
        ]
        L += md_table(["S rank", "Column", "S mean abs SHAP", "T rank", "T mean abs SHAP"], rows)
        L += [""]
    L += [
        "## Raw-data check of the top three features",
        "",
        "Raw uplift = treated rate - control rate per bin with a 95% Wald CI, on train+test "
        "combined (64,000 rows). Continuous features are cut into 5 quantile bins (edges from the "
        "combined data; ties merge bins); binary flags, zip_code and channel use their categories. "
        "Model mean CATE per bin uses the 3,000-row test sample. 'Differs' compares the raw-uplift "
        "highest and lowest bins with a Wald test on the difference of their uplifts; because "
        "those extremes are picked from the same data, this is a lenient screen, not a corrected "
        "test. 'Model agrees' means the model's mean CATE is higher in the raw-highest bin than in "
        "the raw-lowest bin.",
        "",
    ]
    summary_rows = []
    for t in TARGETS:
        for chk in checks[t]:
            c, tab = chk["cmp"], chk["table"]
            L += [f"### {t}: {chk['feat']}", ""]
            rows = [
                [
                    str(idx),
                    str(int(r["n"])),
                    f"{r['uplift']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]",
                    f"{r['model_S']:+.4f}",
                    f"{r['model_T']:+.4f}",
                    str(int(r["n_sample"])),
                ]
                for idx, r in tab.iterrows()
            ]
            L += md_table(
                [
                    "Bin",
                    "n (train+test)",
                    "Raw uplift [95% CI]",
                    "S mean CATE",
                    "T mean CATE",
                    "n in sample",
                ],
                rows,
            )
            sig = "yes" if c["significant"] else "no"
            L += [
                "",
                f"Highest raw bin `{c['high_group']}`, lowest `{c['low_group']}`: difference "
                f"{c['diff']:+.4f} [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] "
                f"(differs beyond CIs: {sig}). Model direction agrees: S-learner "
                f"{'yes' if c['S_agrees'] else 'NO'}, "
                f"T-learner {'yes' if c['T_agrees'] else 'NO'}. "
                f"Spearman of bin uplift vs model mean CATE: S {c['rho_S']:+.2f}, "
                f"T {c['rho_T']:+.2f}.",
                "",
            ]
            summary_rows.append(
                [
                    t,
                    chk["feat"],
                    sig,
                    "yes" if c["S_agrees"] else "NO",
                    "yes" if c["T_agrees"] else "NO",
                ]
            )
    L += ["### Summary table", ""]
    L += md_table(
        ["Target", "Feature", "Raw uplift differs (hi vs lo bin)", "S agrees", "T agrees"],
        summary_rows,
    )
    L += ["", "## Findings", ""]
    L += findings(checks, ranks, spear)
    L += [
        "",
        "## Caveats",
        "",
        "- SHAP describes what the model uses, not a causal effect of the features. Only the raw "
        "randomized subgroup uplifts speak to the data; the features themselves were not "
        "randomized, so a subgroup difference is a difference in the email effect between kinds "
        "of customers, not an effect of changing the feature.",
        "- No conversion learner separated from random in Phase 3 or (by the AUUC sizes) in the "
        "Phase 5a repeated splits, so conversion SHAP patterns may be noise even where they look "
        "tidy.",
        "- Raw subgroup checks cover 6 feature-target pairs with no multiplicity correction, and "
        "the highest-vs-lowest comparison is chosen post hoc, so a 'yes' is weaker evidence than "
        "its CI suggests. A 'no' means the data cannot distinguish the bins, not that they are "
        "equal.",
        "- Model mean CATE per bin comes from a 3,000-row sample and from models fit on the train "
        "split only; raw uplift uses train+test, so the two are not independent (the raw data "
        "includes the rows the models were trained on).",
        "- Intent-to-treat: no information on whether emails were opened.",
        "- Single seed, single fit; no model-fitting variability is included in any interval.",
    ]
    return L


def findings(checks, ranks, spear) -> list[str]:
    """Findings derived mechanically from the numbers."""
    out = []
    for t in TARGETS:
        top = list(ranks[t]["S_grouped"].index[:TOP_K])
        top_t = list(ranks[t]["T_grouped"].index[:TOP_K])
        out.append(
            f"- **{t}**: S-learner top three raw features {', '.join(top)}; T-learner top three "
            f"{', '.join(top_t)}; ranking Spearman (7 raw features) {spear[t]['grouped']:.2f}."
        )
        backed, unbacked, disagree = [], [], []
        for chk in checks[t]:
            c = chk["cmp"]
            if c["significant"] and c["S_agrees"]:
                backed.append(chk["feat"])
            elif c["significant"] and not c["S_agrees"]:
                disagree.append(chk["feat"])
            else:
                unbacked.append(chk["feat"])
        out.append(
            f"  - Backed by the raw subgroup data (raw uplift differs between highest and lowest "
            f"bin beyond the Wald CI and the S-learner's direction agrees): "
            f"{', '.join(backed) if backed else 'none'}."
        )
        out.append(
            f"  - Raw uplift does not differ significantly across bins, so the model pattern is "
            f"not confirmed: {', '.join(unbacked) if unbacked else 'none'}."
        )
        out.append(
            f"  - Raw uplift differs but the S-learner's direction disagrees: "
            f"{', '.join(disagree) if disagree else 'none'}."
        )
        t_dis = [c["feat"] for c in checks[t] if not c["cmp"]["T_agrees"]]
        out.append(
            f"  - T-learner direction disagrees with the raw highest-vs-lowest bins for: "
            f"{', '.join(t_dis) if t_dis else 'none'}."
        )
    out.append(
        "- SHAP describes what the model uses, not a causal effect of the features. "
        "No conversion learner separated from random in Phase 3 or in the repeated splits, so "
        "conversion SHAP patterns may be noise; treat conversion patterns without raw backing as "
        "noise."
    )
    return out


def main() -> int:
    """Run Phase 5b."""
    warnings.filterwarnings("ignore")
    args = parse_args()
    setup_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    df = load_hillstrom(config.raw_data_path, verbose=False)
    train, test = split_train_test(df)
    x_tr, x_te = make_features(train, test)
    t_tr = train["treatment"].to_numpy()
    print(f"Train {len(train)} rows, test {len(test)} rows")

    bg = sample_rows(x_tr, N_BACKGROUND, SHAP_SEED)
    sample = sample_rows(test, N_EXPLAIN, SHAP_SEED)
    x_eval = x_te.loc[sample.index]
    combined = pd.concat([train, test])

    res: dict[str, dict[str, CateShap]] = {}
    ranks: dict[str, dict] = {}
    spear: dict[str, dict] = {}
    meta = {"s_match": 0.0, "t_match": 0.0}
    for target in TARGETS:
        y_tr = train[target].to_numpy()
        start = time.time()
        s_model = fit_s_model(x_tr, t_tr, y_tr)
        m1, m0 = fit_t_models(x_tr, t_tr, y_tr)
        s_res = s_cate_shap(s_model, bg, x_eval)
        t_res = t_cate_shap(m1, m0, bg, x_eval)
        res[target] = {"S": s_res, "T": t_res}
        print(
            f"[{target}] SHAP done in {time.time() - start:.0f}s; additivity max error "
            f"S={s_res.max_error:.2e}, T={t_res.max_error:.2e}; nudged entries "
            f"S={s_res.n_nudged}, T={t_res.n_nudged}; reverted "
            f"{s_res.n_nudge_reverted + t_res.n_nudge_reverted}"
        )
        meta["s_match"] = max(
            meta["s_match"], float(np.abs(s_learner(x_tr, t_tr, y_tr, x_eval) - s_res.cate).max())
        )
        meta["t_match"] = max(
            meta["t_match"], float(np.abs(t_learner(x_tr, t_tr, y_tr, x_eval) - t_res.cate).max())
        )
        for name, r in (("S", s_res), ("T", t_res)):
            if r.max_error > ADDITIVITY_TOL:
                print(f"ADDITIVITY FAILED for {target} {name}-learner: {r.max_error:.3e}")
                return 1
        ranks[target] = {
            "S_column": rank_by_mean_abs(s_res.phi),
            "T_column": rank_by_mean_abs(t_res.phi),
            "S_grouped": rank_by_mean_abs(grouped_phi(s_res.phi)),
            "T_grouped": rank_by_mean_abs(grouped_phi(t_res.phi)),
        }
        spear[target] = {
            "grouped": float(
                spearmanr(
                    ranks[target]["S_grouped"],
                    ranks[target]["T_grouped"].loc[ranks[target]["S_grouped"].index],
                ).statistic
            ),
            "column": float(
                spearmanr(
                    ranks[target]["S_column"],
                    ranks[target]["T_column"].loc[ranks[target]["S_column"].index],
                ).statistic
            ),
        }
        print(f"[{target}] S-learner ranking (raw features):")
        print(ranks[target]["S_grouped"].round(5).to_string())
        print(f"[{target}] T-learner ranking (raw features):")
        print(ranks[target]["T_grouped"].round(5).to_string())
        print(f"[{target}] Spearman S vs T: {spear[target]['grouped']:.3f}")

    assert set(group_columns(list(x_eval.columns))) == set(RAW_FEATURES)
    plot_summary(res, x_eval, args.out_dir / "shap_summary.png")
    plot_dependence(res, ranks, sample, args.out_dir / "shap_dependence.png")

    checks: dict[str, list[dict]] = {}
    for target in TARGETS:
        checks[target] = [
            subgroup_check(
                combined,
                sample,
                res[target]["S"].cate,
                res[target]["T"].cate,
                target,
                feat,
            )
            for feat in ranks[target]["S_grouped"].index[:TOP_K]
        ]
        for chk in checks[target]:
            c = chk["cmp"]
            print(
                f"[{target}] {chk['feat']}: diff {c['diff']:+.4f} "
                f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}] significant={c['significant']} "
                f"S_agrees={c['S_agrees']} T_agrees={c['T_agrees']}"
            )
    plot_subgroups(checks, args.out_dir / "subgroup_uplift.png")

    lines = build_report(res, ranks, spear, checks, meta)
    (args.out_dir / "explainability.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_dir / 'explainability.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
