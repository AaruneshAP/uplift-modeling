"""Entry point for Phase 3: uplift learners vs the Phase 2 response model and random targeting."""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from uplift.baselines import fit_response_model, score_response
from uplift.bootstrap import N_BOOT, BootstrapResult, bootstrap_metrics
from uplift.config import load_config
from uplift.data import load_hillstrom
from uplift.learners import LEARNERS, control_only_propensity, make_features
from uplift.metrics import qini_curve
from uplift.split import split_train_test

TARGETS: tuple[str, ...] = ("conversion", "visit")
RESPONSE = "Response model (Phase 2)"
K_KEYS: tuple[str, ...] = ("uplift@10", "uplift@20", "uplift@30")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run Phase 3 uplift learner comparison.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/phase3"))
    return parser.parse_args()


def fmt(res: BootstrapResult, key: str, digits: int = 5) -> str:
    """Format ``point [lo, hi]`` for a metric."""
    lo, hi = res.ci(key)
    return f"{res.point[key]:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def paired_diff(a: BootstrapResult, b: BootstrapResult, key: str) -> tuple[float, float, float]:
    """Point difference and paired-bootstrap 95% CI of ``a[key] - b[key]`` (same resamples)."""
    diff = a.draws[key] - b.draws[key]
    lo, hi = np.nanpercentile(diff, [2.5, 97.5])
    return a.point[key] - b.point[key], float(lo), float(hi)


def fmt_diff(a: BootstrapResult, b: BootstrapResult, key: str, digits: int = 5) -> str:
    """Format a paired difference as ``d [lo, hi]``."""
    d, lo, hi = paired_diff(a, b, key)
    return f"{d:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def excludes_zero(lo: float, hi: float) -> bool:
    """True when the interval does not contain 0."""
    return not (lo <= 0.0 <= hi)


def plot_learners(scores: dict[str, dict], y_by_target: dict, t: np.ndarray, out: Path) -> None:
    """Qini curves per learner plus the response model and random targeting."""
    colors = {
        RESPONSE: "#888888",
        "S-learner": "#4c78a8",
        "T-learner": "#f58518",
        "X-learner": "#54a24b",
        "DR-learner": "#b279a2",
        "Uplift forest": "#e45756",
    }
    style = {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    }
    with plt.style.context("default"), plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, target in zip(axes, TARGETS, strict=True):
            y = y_by_target[target]
            end = None
            for name, sc in scores[target].items():
                if name not in colors:
                    continue
                q, qini = qini_curve(y, t, sc)
                end = qini[-1]
                ls = ":" if name == RESPONSE else "-"
                ax.plot(q, qini, color=colors[name], ls=ls, lw=1.8, label=name)
            ax.plot([0, 1], [0, end], color="black", ls="--", lw=1.3, label="Random targeting")
            ax.set_title(f"Qini curves: {target}")
            ax.set_xlabel("Fraction of test set targeted (ranked by score)")
            ax.set_ylabel("Incremental outcomes (Qini)")
            ax.grid(alpha=0.3)
            ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)


def learner_findings(boots: dict[str, dict[str, BootstrapResult]]) -> list[str]:
    """Findings from the learner table, from the numbers only."""
    lines: list[str] = []
    for target in TARGETS:
        b = boots[target]
        resp = b[RESPONSE]
        lines.append(f"- **{target}**: test ATE {fmt(resp, 'ate')}.")
        better_random, beats_resp, worse_resp = [], [], []
        for name in LEARNERS:
            r = b[name]
            lo, hi = r.ci("auuc")
            if excludes_zero(lo, hi) and r.point["auuc"] > 0:
                better_random.append(f"{name} ({fmt(r, 'auuc')})")
            d, dlo, dhi = paired_diff(r, resp, "auuc")
            if excludes_zero(dlo, dhi):
                (beats_resp if d > 0 else worse_resp).append(f"{name} ({d:+.5f})")
        lines.append(
            "  - AUUC significantly above random (CI excludes 0): "
            + (", ".join(better_random) if better_random else "none")
            + "."
        )
        lines.append(
            "  - AUUC significantly above the response model (paired CI excludes 0): "
            + (", ".join(beats_resp) if beats_resp else "none")
            + "."
        )
        if worse_resp:
            lines.append(
                "  - AUUC significantly below the response model: " + ", ".join(worse_resp) + "."
            )
        weak = [
            n
            for n in (RESPONSE, *LEARNERS)
            if not excludes_zero(*b[n].ci("auuc")) or b[n].point["auuc"] <= 0
        ]
        if weak:
            lines.append(
                "  - Weak or indistinguishable from random (AUUC CI includes 0 or point <= 0): "
                + ", ".join(weak)
                + "."
            )
        best = max(LEARNERS, key=lambda n: b[n].point["auuc"])
        lines.append(
            f"  - Highest point-estimate AUUC among learners: {best} "
            f"({fmt(b[best], 'auuc')}); response model {fmt(resp, 'auuc')}."
        )
        for name in LEARNERS:
            r = b[name]
            good = []
            for k in K_KEYS:
                diff = r.draws[k] - r.draws["ate"]
                dlo, dhi = np.nanpercentile(diff, [2.5, 97.5])
                if dlo > 0:
                    good.append(k)
            if good:
                lines.append(
                    f"  - {name}: {', '.join(good)} significantly above test ATE (paired CI)."
                )
    return lines


def diagnostic(boots, spear, y_visit_boot_prop) -> tuple[list[str], list[str]]:
    """Return (table lines, interpretation lines) for the visit propensity diagnostic."""
    resp = boots["visit"][RESPONSE]
    prop = y_visit_boot_prop
    lines = [
        "Spearman rank correlations of test-set scores (visit):",
        "",
        "| Pair | Spearman rho |",
        "|---|---:|",
    ]
    for label, v in spear.items():
        lines.append(f"| {label} | {v:.4f} |")
    lines += [
        "",
        "AUUC on visit (95% bootstrap CI):",
        "",
        "| Ranking | AUUC | AUUC diff vs response model (paired) |",
        "|---|---|---|",
        f"| Response model (treated-only) | {fmt(resp, 'auuc')} | 0 |",
        f"| Control-only propensity | {fmt(prop, 'auuc')} | {fmt_diff(prop, resp, 'auuc')} |",
        f"| T-learner CATE | {fmt(boots['visit']['T-learner'], 'auuc')} | "
        f"{fmt_diff(boots['visit']['T-learner'], resp, 'auuc')} |",
    ]
    rho = spear["Response model vs control-only propensity"]
    d, dlo, dhi = paired_diff(resp, prop, "auuc")
    close = not excludes_zero(dlo, dhi)
    plo, phi = prop.ci("auuc")
    interp = [
        f"- Response-model vs control-only propensity scores: Spearman rho = {rho:.3f} "
        "(threshold used for 'high': 0.7).",
        f"- Propensity-only ranking has AUUC {fmt(prop, 'auuc')} "
        f"({'CI excludes 0' if excludes_zero(plo, phi) else 'CI includes 0'}); "
        "response model minus "
        f"propensity AUUC = {d:+.5f}, paired CI [{dlo:+.5f}, {dhi:+.5f}] "
        f"({'includes' if close else 'excludes'} 0).",
    ]
    if rho > 0.7 and close:
        interp.append(
            "- The response model's visit AUUC is statistically indistinguishable from ranking by "
            "no-email propensity, and the two scores are highly correlated. This is consistent "
            "with the visit 'uplift' being mostly baseline propensity (heavy visitors visit more "
            "with or without the email, and the effect scales with the base rate)."
        )
    elif rho > 0.7:
        interp.append(
            "- The scores are highly correlated, but the AUUCs differ significantly, so baseline "
            "propensity explains much but not clearly all of the response model's visit result."
        )
    else:
        interp.append(
            "- The correlation is not high, so baseline propensity alone does not obviously "
            "explain the response model's ranking."
        )
    rho_pt = spear["Control-only propensity vs T-learner CATE"]
    rho_rt = spear["Response model vs T-learner CATE"]
    interp.append(
        f"- The T-learner CATE correlates {rho_pt:+.3f} with baseline propensity and "
        f"{rho_rt:+.3f} with the response model, so the CATE ranking is a different ranking from "
        "both."
    )
    interp.append(
        "- Caveat: this is correlational. The intervals do not include model-fitting variability, "
        "and a high propensity-uplift correlation can also reflect a real multiplicative email "
        "effect, so the data cannot fully separate the two explanations."
    )
    return lines, interp


def main() -> None:
    """Run the Phase 3 pipeline."""
    warnings.filterwarnings("ignore")
    args = parse_args()
    config = load_config(args.config)
    df = load_hillstrom(config.raw_data_path, verbose=False)
    train, test = split_train_test(df)
    x_tr, x_te = make_features(train, test)
    t_tr = train["treatment"].to_numpy()
    t_te = test["treatment"].to_numpy()
    arms = test["arm"].astype(str).to_numpy()
    print(f"Train {len(train)} rows, test {len(test)} rows")

    scores: dict[str, dict[str, np.ndarray]] = {}
    boots: dict[str, dict[str, BootstrapResult]] = {}
    y_by_target = {}
    prop_boot = None
    spear: dict[str, float] = {}
    for target in TARGETS:
        y_tr = train[target].to_numpy()
        y_te = test[target].to_numpy()
        y_by_target[target] = y_te
        model, cols = fit_response_model(train, target)
        scores[target] = {RESPONSE: score_response(model, cols, test).to_numpy()}
        for name, fn in LEARNERS.items():
            start = time.time()
            scores[target][name] = np.asarray(fn(x_tr, t_tr, y_tr, x_te), dtype=float)
            print(f"[{target}] {name}: fit+score {time.time() - start:.1f}s")
        boots[target] = {
            name: bootstrap_metrics(y_te, t_te, sc, arms) for name, sc in scores[target].items()
        }
        if target == "visit":
            prop = control_only_propensity(x_tr, t_tr, y_tr, x_te)
            prop_boot = bootstrap_metrics(y_te, t_te, prop, arms)
            s = scores[target]
            spear = {
                "Response model vs control-only propensity": spearmanr(s[RESPONSE], prop).statistic,
                "Response model vs T-learner CATE": spearmanr(
                    s[RESPONSE], s["T-learner"]
                ).statistic,
                "Control-only propensity vs T-learner CATE": spearmanr(
                    prop, s["T-learner"]
                ).statistic,
            }
            scores[target]["Control-only propensity"] = prop

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_learners(scores, y_by_target, t_te, args.out_dir / "qini_by_learner.png")

    lines = ["# Phase 3 Summary: Uplift Learners vs Response Model", ""]
    lines += [
        f"Test set: {len(test)} rows (same 70/30 arm-stratified split, seed 42, as Phase 2). "
        "Treatment = any email vs No E-Mail (intent-to-treat). Bootstrap: "
        f"{N_BOOT} arm-stratified resamples of the test set, seed 42, 95% percentile intervals; "
        "the same resamples are used for every model, so differences are paired. "
        "AUUC is the area between the Qini curve and the random line divided by n (0 = random). "
        "Models are not refit inside the bootstrap.",
        "",
    ]
    for target in TARGETS:
        b = boots[target]
        lines += [
            f"## Learner comparison: {target}",
            "",
            "| Model | AUUC | Uplift@10% | Uplift@20% | Uplift@30% "
            "| AUUC diff vs response (paired) |",
            "|---|---|---|---|---|---|",
        ]
        resp = b[RESPONSE]
        ate = fmt(resp, "ate")
        lines.append(
            f"| Random targeting (uplift@k = test ATE) | 0 | {ate} | {ate} | {ate} | n/a |"
        )
        for name in (RESPONSE, *LEARNERS):
            r = b[name]
            cells = " | ".join(fmt(r, k) for k in ("auuc", *K_KEYS))
            d = "0 (reference)" if name == RESPONSE else fmt_diff(r, resp, "auuc")
            lines.append(f"| {name} | {cells} | {d} |")
        lines.append("")
    lines += ["## Phase 2 visit diagnostic: is the visit result baseline propensity?", ""]
    diag_lines, interp = diagnostic(boots, spear, prop_boot)
    lines += diag_lines + ["", *interp, ""]
    lines += [
        "## Limitations",
        "",
        "- Intent-to-treat only: Hillstrom has no exposure flag, so effects are of being sent an "
        "email, not of reading it.",
        "- Bootstrap CIs resample the test set with fixed scores. Models are not refit, so the "
        "intervals do not capture model-fitting variability.",
        "- No hyperparameter tuning; all LightGBM models use fixed settings. The uplift forest is "
        "from causalml (scikit-uplift 0.5.1 has none) and uses its default max_features.",
        "- One dataset (Hillstrom), one split.",
        "- Multiple comparisons: 5 learners x 3 cutoffs x 2 outcomes are compared without "
        "adjustment, so a few intervals that exclude 0 may be chance.",
        "- Learner selection: no learner was selected on the test set; any later use of a "
        "learner for decisions must be pre-specified or chosen on training data.",
        "",
        "## Findings (from the numbers above)",
        "",
        *learner_findings(boots),
        "",
        "![Qini by learner](qini_by_learner.png)",
        "",
    ]
    (args.out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    for target in TARGETS:
        print(f"[{target}] AUUC (95% CI), paired diff vs response model:")
        for name in (RESPONSE, *LEARNERS):
            r = boots[target][name]
            extra = (
                "" if name == RESPONSE else f"  diff {fmt_diff(r, boots[target][RESPONSE], 'auuc')}"
            )
            print(f"  {name}: {fmt(r, 'auuc')}{extra}")
    print("Visit diagnostic Spearman:", {k: round(float(v), 4) for k, v in spear.items()})
    print(f"Control-only propensity AUUC: {fmt(prop_boot, 'auuc')}")
    print(f"Wrote {args.out_dir / 'summary.md'} and {args.out_dir / 'qini_by_learner.png'}")


if __name__ == "__main__":
    main()
