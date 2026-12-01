"""Entry point for Phase 2: split, response-model baseline, metrics, bootstrap, reports."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from uplift.baselines import fit_response_model, score_response
from uplift.bootstrap import BAND_GRID, N_BOOT, BootstrapResult, bootstrap_metrics
from uplift.config import load_config
from uplift.data import load_hillstrom
from uplift.metrics import K_FRACTIONS, crosscheck_sklift, qini_curve, target_all_qini
from uplift.split import arm_ratios, save_split, split_train_test

TARGETS: tuple[str, ...] = ("conversion", "visit")
METRIC_ROWS: tuple[tuple[str, str], ...] = (
    ("auuc", "AUUC (vs random, per row)"),
    ("uplift@10", "Uplift@10%"),
    ("uplift@20", "Uplift@20%"),
    ("uplift@30", "Uplift@30%"),
    ("ate", "Random targeting uplift@k (= test ATE = target-all)"),
    ("target_all_qini", "Target-all Qini(1) (incremental outcomes, test set)"),
)
# An average effect is 'borderline' when its CI lower bound is within this fraction
# of the CI width above 0.
BORDERLINE_WIDTH_FRACTION = 0.1


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run Phase 2 response-model baseline.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/phase2"))
    parser.add_argument("--split-path", type=Path, default=Path("data/processed/phase2_split.csv"))
    return parser.parse_args()


def fmt_ci(res: BootstrapResult, name: str, digits: int = 5) -> str:
    """Format ``point [lo, hi]``."""
    lo, hi = res.ci(name)
    return f"{res.point[name]:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def plot_qini(results: dict[str, dict], out_path: Path) -> None:
    """Qini curves with the random line and a bootstrap band for each target."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, target in zip(axes, TARGETS, strict=True):
        q, qini = results[target]["curve"]
        res: BootstrapResult = results[target]["boot"]
        lo, hi = np.percentile(res.curve_draws, [2.5, 97.5], axis=0)
        ax.fill_between(BAND_GRID, lo, hi, color="#4c78a8", alpha=0.25, label="95% bootstrap band")
        ax.plot(q, qini, color="#4c78a8", lw=2, label="Response model")
        ax.plot([0, 1], [0, qini[-1]], color="#888888", ls="--", lw=1.5, label="Random targeting")
        ax.set_title(f"Qini curve: {target}")
        ax.set_xlabel("Fraction of test set targeted (ranked by response score)")
        ax.set_ylabel("Incremental outcomes (Qini)")
        ax.grid(alpha=0.3)
        ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def findings(results: dict[str, dict]) -> list[str]:
    """Write findings from the numbers only."""
    lines: list[str] = []
    for target in TARGETS:
        res: BootstrapResult = results[target]["boot"]
        ate = res.point["ate"]
        alo, ahi = res.ci("ate")
        sig = not (alo <= 0.0 <= ahi)
        width = ahi - alo
        borderline = sig and alo < BORDERLINE_WIDTH_FRACTION * width
        suffix = (
            " The lower bound is close to 0, so this effect is borderline." if borderline else ""
        )
        lines.append(
            f"- **{target}, average effect**: test ATE (= target-all = random-targeting uplift@k) "
            f"is {ate:.5f}, 95% CI [{alo:.5f}, {ahi:.5f}]. The CI "
            f"{'excludes' if sig else 'includes'} 0, so the email "
            f"{'has a significant average effect' if sig else 'has no significant average effect'}"
            f" on {target} in the test set.{suffix}"
        )
        lo, hi = res.ci("auuc")
        point = res.point["auuc"]
        includes_zero = lo <= 0.0 <= hi
        if includes_zero:
            verdict = (
                f"The response model's {target} AUUC is not distinguishable from random targeting: "
                "the point estimate is "
                f"{point:.5f} and the 95% CI [{lo:.5f}, {hi:.5f}] includes 0. The result is weak."
            )
        elif point > 0:
            verdict = (
                f"The response model's AUUC beats random targeting: {point:.5f}, "
                f"95% CI [{lo:.5f}, {hi:.5f}] excludes 0."
            )
        else:
            verdict = (
                f"The response model is reliably worse than random: AUUC {point:.5f}, "
                f"95% CI [{lo:.5f}, {hi:.5f}]."
            )
        lines.append(f"- **{target}, ranking quality**: {verdict}")
        for k in ("uplift@10", "uplift@20", "uplift@30"):
            klo, khi = res.ci(k)
            diff = res.draws[k] - res.draws["ate"]
            dlo, dhi = np.nanpercentile(diff, [2.5, 97.5])
            dpoint = res.point[k] - ate
            above = "excludes" if not (dlo <= 0.0 <= dhi) else "includes"
            lines.append(
                f"  - {k} = {res.point[k]:.5f} [{klo:.5f}, {khi:.5f}] vs test ATE {ate:.5f}: "
                f"difference {dpoint:+.5f}, paired bootstrap 95% CI [{dlo:.5f}, {dhi:.5f}] "
                f"{above} 0."
            )
    return lines


def write_summary(
    out_path: Path,
    sizes: dict[str, int],
    ratios: dict[str, dict[str, float]],
    results: dict[str, dict],
    checks: dict[str, dict[str, float]],
) -> None:
    """Write reports/phase2/summary.md from computed values only."""
    n_test = results["n_test"]
    lines = ["# Phase 2 Summary: Response-Model Baseline", ""]
    lines += ["## Split (stratified on arm, 70/30, random_state=42)", ""]
    lines += ["| Split | Rows | " + " | ".join(ratios["train"]) + " |"]
    lines += ["|---|---:|" + "---:|" * len(ratios["train"])]
    for name in ("train", "test"):
        cells = " | ".join(f"{v:.4%}" for v in ratios[name].values())
        lines.append(f"| {name} | {sizes[name]} | {cells} |")
    gap = max(abs(ratios["train"][a] - ratios["test"][a]) for a in ratios["train"])
    lines += [
        "",
        f"Max arm-ratio gap between train and test: {gap * 100:.4f} percentage points.",
        "",
    ]

    lines += [
        "## Response model results (test set, treated-only training)",
        "",
        f"Bootstrap: {N_BOOT} arm-stratified resamples of the test set, seed 42, "
        "95% percentile intervals. Cells show `point [lo, hi]`. Uplift is any email vs "
        "No E-Mail. AUUC is the area between the Qini curve and the random line divided by "
        "n (0 = random).",
        "",
        "| Metric | Conversion | Visit |",
        "|---|---|---|",
    ]
    for key, label in METRIC_ROWS:
        digits = 3 if key == "target_all_qini" else 5
        row = " | ".join(fmt_ci(results[t]["boot"], key, digits) for t in TARGETS)
        lines.append(f"| {label} | {row} |")

    lines += ["", "## Reference numbers", ""]
    lines += ["| Reference | Conversion | Visit |", "|---|---:|---:|"]
    lines.append("| Random targeting AUUC (by construction) | 0 | 0 |")
    lines.append(
        "| Qini(1)/n: incremental outcomes per customer in the population | "
        + " | ".join(f"{results[t]['target_all'] / n_test:.5f}" for t in TARGETS)
        + " |"
    )
    lines.append("")
    lines.append(
        "Qini(1)/n equals the ATE times the treated share (N_t/n, about 2/3), so it is NOT the "
        "benchmark for uplift@k; the benchmark is the test ATE in the results table."
    )

    lines += ["", f"## Bootstrap Monte Carlo error (B = {N_BOOT})", ""]
    lines += [
        "| Target | Bootstrap SD of AUUC | MC SE of mean (SD/sqrt(B)) | "
        "MC SE of 2.5% endpoint | MC SE of 97.5% endpoint |",
        "|---|---:|---:|---:|---:|",
    ]
    for t in TARGETS:
        r: BootstrapResult = results[t]["boot"]
        sd = float(np.std(r.draws["auuc"], ddof=1))
        lines.append(
            f"| {t} | {sd:.6f} | {r.mc_se_mean('auuc'):.6f} | "
            f"{r.mc_se_endpoint('auuc', 0.025):.6f} | {r.mc_se_endpoint('auuc', 0.975):.6f} |"
        )

    lines += ["", "## Cross-check against scikit-uplift (test set)", ""]
    lines += [
        "| Quantity | Conversion | Visit |",
        "|---|---:|---:|",
        f"| Distinct scores (of {n_test} rows) | "
        + " | ".join(str(int(checks[t]["n_distinct_scores"])) for t in TARGETS)
        + " |",
    ]
    for key, label in (
        ("max_abs_qini_diff", "Max abs Qini-curve diff (at sklift x points)"),
        ("abs_auuc_diff_row", "AUUC diff, row-by-row curve vs sklift area"),
        ("abs_auuc_diff_collapsed", "AUUC diff, tie-collapsed curve vs sklift area"),
        ("abs_qini_auc_score_diff", "Tie-collapsed normalized AUUC vs sklift qini_auc_score"),
    ):
        lines.append(f"| {label} | " + " | ".join(f"{checks[t][key]:.3e}" for t in TARGETS) + " |")
    lines += [
        "",
        "The row-by-row AUUC used for the headline numbers differs from scikit-uplift only "
        "because scores tie: scikit-uplift evaluates the curve at distinct score thresholds "
        "and draws one chord across each tied block, while the row-by-row curve is linear "
        "inside the block. With the tie-collapsed convention the two agree to the tolerance "
        "above.",
        "",
        "## Findings (from the numbers above)",
        "",
        *findings(results),
        "",
        "![Qini curves](qini_curves.png)",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """Run the full Phase 2 pipeline."""
    args = parse_args()
    config = load_config(args.config)
    df = load_hillstrom(config.raw_data_path, verbose=False)

    train, test = split_train_test(df)
    save_split(train, test, args.split_path)
    sizes = {"train": len(train), "test": len(test)}
    ratios = {
        "train": {str(k): float(v) for k, v in arm_ratios(train).items()},
        "test": {str(k): float(v) for k, v in arm_ratios(test).items()},
    }
    print(f"Split sizes: {sizes}")

    t = test["treatment"].to_numpy()
    arms = test["arm"].astype(str).to_numpy()
    results: dict[str, dict] = {"n_test": len(test)}
    checks: dict[str, dict[str, float]] = {}
    for target in TARGETS:
        model, cols = fit_response_model(train, target)
        scores = score_response(model, cols, test).to_numpy()
        y = test[target].to_numpy()
        results[target] = {
            "curve": qini_curve(y, t, scores),
            "boot": bootstrap_metrics(y, t, scores, arms),
            "target_all": target_all_qini(y, t),
        }
        res = crosscheck_sklift(y, t, scores)
        print(f"sklift cross-check [{target}]: {res}")
        checks[target] = res
        assert res["max_abs_qini_diff"] < 1e-6, f"sklift mismatch for {target}: {res}"
        assert res["abs_auuc_diff_collapsed"] < 1e-6, f"AUUC mismatch for {target}: {res}"
        assert res["abs_qini_auc_score_diff"] < 1e-6, f"qini_auc_score mismatch for {target}: {res}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_summary(args.out_dir / "summary.md", sizes, ratios, results, checks)
    plot_qini(results, args.out_dir / "qini_curves.png")

    print("k fractions:", K_FRACTIONS)
    for target in TARGETS:
        r: BootstrapResult = results[target]["boot"]
        print(f"[{target}]")
        for key, _label in METRIC_ROWS:
            print(f"  {key}: {fmt_ci(r, key)}")
        print(f"  MC SE of bootstrap AUUC mean: {r.mc_se_mean('auuc'):.3e}")
    print(f"Wrote {args.out_dir / 'summary.md'} and {args.out_dir / 'qini_curves.png'}")


if __name__ == "__main__":
    main()
