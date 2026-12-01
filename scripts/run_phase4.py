"""Entry point for Phase 4: choose a contact fraction on TRAIN, evaluate profit once on TEST."""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from uplift.bootstrap import BOOT_SEED, N_BOOT
from uplift.config import load_config
from uplift.data import load_hillstrom
from uplift.decision import (
    BASE_COST,
    BASE_MARGIN,
    COSTS,
    CV_SEED,
    FRACTIONS,
    MARGINS,
    MODEL_NAMES,
    N_FOLDS,
    RESPONSE,
    KChoice,
    LabeledScores,
    bootstrap_profits,
    choose_k,
    cross_fit_scores,
    fit_and_score,
    model_fit_score,
    percentile_ci,
    profit_curve,
)
from uplift.learners import make_features
from uplift.split import split_train_test

HEADLINE = "S-learner"  # specified before looking at any profit result (see summary.md)
ASSUME = "ASSUMPTION"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run Phase 4 targeting decision analysis.")
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/phase4"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache/phase4_scores.npz"))
    parser.add_argument(
        "--use-cache", action="store_true", help="Load saved scores instead of refitting."
    )
    return parser.parse_args()


def compute_scores(train, test, x_tr, x_te, cache: Path, use_cache: bool):
    """Out-of-fold train scores and full-train fits scored on test, for every model."""
    if use_cache and cache.exists():
        z = np.load(cache)
        print(f"Loaded cached scores from {cache}")
        return (
            {m: z[f"oof::{m}"] for m in MODEL_NAMES},
            {m: z[f"test::{m}"] for m in MODEL_NAMES},
        )
    arms_tr = train["arm"].astype(str).to_numpy()
    oof: dict[str, np.ndarray] = {}
    test_scores: dict[str, np.ndarray] = {}
    for name in MODEL_NAMES:
        start = time.time()
        oof[name], _ = cross_fit_scores(model_fit_score(name, train, x_tr), arms_tr)
        mid = time.time()
        # Phase 3 did not persist its scores, so every model is refit here on full train
        # (same hyperparameters, same seeds) rather than reusing Phase 3 fits.
        test_scores[name] = fit_and_score(name, train, x_tr, test, x_te)
        print(f"{name}: OOF {mid - start:.0f}s, full fit {time.time() - mid:.0f}s")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache,
        **{f"oof::{m}": v for m, v in oof.items()},
        **{f"test::{m}": v for m, v in test_scores.items()},
    )
    return oof, test_scores


def pct(k: float) -> str:
    """Format a fraction as a percentage."""
    return f"{k * 100:.0f}%"


def fmt_ci(point: float, draws: np.ndarray, digits: int = 1) -> str:
    """Format ``point [lo, hi]``."""
    lo, hi = percentile_ci(draws)
    return f"{point:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def fmt_diff(a: float, b: float, da: np.ndarray, db: np.ndarray, digits: int = 1) -> str:
    """Format a paired difference ``a - b`` with its paired-bootstrap interval."""
    lo, hi = percentile_ci(da - db)
    return f"{a - b:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def sig(da: np.ndarray, db: np.ndarray) -> int:
    """+1 / -1 if the paired CI of ``a - b`` excludes 0 above / below, else 0."""
    lo, hi = percentile_ci(da - db)
    return 1 if lo > 0 else (-1 if hi < 0 else 0)


def plot_curves(test, scores, kstar, out: Path) -> None:
    """Test profit per 1,000 vs fraction targeted for headline, response and random."""
    y, t = test["spend"].to_numpy(), test["treatment"].to_numpy()
    style = {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "legend.fontsize": 9,
    }
    colors = {HEADLINE: "#4c78a8", RESPONSE: "#e45756"}
    curves = {
        m: profit_curve(y, t, scores[m], BASE_MARGIN, BASE_COST) for m in (HEADLINE, RESPONSE)
    }
    all_profit = float(curves[HEADLINE][-1])  # k = 100% is identical for every model
    with plt.style.context("default"), plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(9, 5.5))
        x = np.r_[0.0, FRACTIONS]
        for m, c in curves.items():
            ax.plot(x, np.r_[0.0, c], color=colors[m], lw=2, label=f"{m}")
            ks = kstar[m]
            yk = 0.0 if ks == 0 else float(c[int(round(ks * 100)) - 1])
            ax.scatter([ks], [yk], color=colors[m], s=70, zorder=5, edgecolor="black")
            ax.annotate(
                f"k* = {pct(ks)}",
                (ks, yk),
                textcoords="offset points",
                xytext=(-60, -55 if m == RESPONSE else 22),
                ha="right",
                color=colors[m],
                bbox={"boxstyle": "round", "fc": "white", "ec": colors[m]},
                arrowprops={"arrowstyle": "-", "color": colors[m]},
            )
        ax.plot(x, x * all_profit, color="black", ls="--", lw=1.3, label="Random targeting")
        ax.scatter(
            [1.0], [all_profit], marker="D", color="black", s=60, zorder=6, label="Target all"
        )
        ax.axhline(0, color="grey", lw=0.8)
        ax.set_ylim(top=max(float(np.nanmax(c)) for c in curves.values()) + 45)
        ax.set_xlabel("Fraction of test customers contacted (ranked by score)")
        ax.set_ylabel("Incremental profit per 1,000 customers ($)")
        ax.set_title(
            f"Test profit vs fraction targeted ({ASSUME}: margin {BASE_MARGIN}, "
            f"cost ${BASE_COST}/contact)"
        )
        ax.grid(alpha=0.3)
        ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)


def plot_sensitivity(diff: np.ndarray, flags: np.ndarray, out: Path) -> None:
    """Heatmap of headline minus target-all test profit per 1,000 over margin x cost."""
    style = {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 11,
    }
    vmax = max(float(np.abs(diff).max()), 1e-9)
    with plt.style.context("default"), plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        im = ax.imshow(diff, cmap="RdBu", norm=TwoSlopeNorm(0.0, -vmax, vmax), aspect="auto")
        ax.set_xticks(range(len(COSTS)), [f"${c:.2f}" for c in COSTS])
        ax.set_yticks(range(len(MARGINS)), [f"{m:.1f}" for m in MARGINS])
        ax.set_xlabel(f"Cost per contact, dollars ({ASSUME})")
        ax.set_ylabel(f"Margin ({ASSUME})")
        ax.set_title(f"{HEADLINE} minus target-all: test profit per 1,000 customers ($)")
        for i in range(len(MARGINS)):
            for j in range(len(COSTS)):
                star = "*" if flags[i, j] else ""
                ax.text(j, i, f"{diff[i, j]:+.1f}{star}", ha="center", va="center", fontsize=10)
        fig.colorbar(im, ax=ax, label="$ per 1,000 customers")
        fig.text(
            0.01, 0.01, "* paired 95% bootstrap CI excludes 0", fontsize=9, ha="left", va="bottom"
        )
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(out, dpi=150)
        plt.close(fig)


def main() -> None:
    """Run the Phase 4 pipeline."""
    warnings.filterwarnings("ignore")
    args = parse_args()
    config = load_config(args.config)
    df = load_hillstrom(config.raw_data_path, verbose=False)
    train, test = split_train_test(df)
    x_tr, x_te = make_features(train, test)
    print(f"Train {len(train)} rows, test {len(test)} rows")
    oof, test_scores = compute_scores(train, test, x_tr, x_te, args.cache, args.use_cache)

    y_tr, t_tr = train["spend"].to_numpy(), train["treatment"].to_numpy()
    y_te, t_te = test["spend"].to_numpy(), test["treatment"].to_numpy()
    arms_te = test["arm"].astype(str).to_numpy()

    # ---- Step 3: k* on TRAIN only (out-of-fold scores), for every (margin, cost) cell ----
    def train_choice(model: str, margin: float, cost: float) -> KChoice:
        return choose_k(LabeledScores(oof[model], y_tr, t_tr, split="train"), margin, cost)

    choices = {
        (m, mg, c): train_choice(m, mg, c) for m in MODEL_NAMES for mg in MARGINS for c in COSTS
    }
    base = {m: choices[(m, BASE_MARGIN, BASE_COST)] for m in MODEL_NAMES}
    kstar = {m: base[m].k_star for m in MODEL_NAMES}
    train_all = {
        m: float(base[m].curve[-1]) for m in MODEL_NAMES
    }  # target-all on train (same for all)

    # ---- Step 4/5: one paired bootstrap of the TEST set covering every request ----
    requests = []
    for m in MODEL_NAMES:
        requests.append((("base", m), m, kstar[m], BASE_MARGIN, BASE_COST))
    requests += [
        (("base", "all"), RESPONSE, 1.0, BASE_MARGIN, BASE_COST),
        (("base", "none"), RESPONSE, 0.0, BASE_MARGIN, BASE_COST),
    ]
    for mg in MARGINS:
        for c in COSTS:
            requests.append((("all", mg, c), RESPONSE, 1.0, mg, c))
            for m in (HEADLINE, RESPONSE):
                requests.append(((m, mg, c), m, choices[(m, mg, c)].k_star, mg, c))
    points, draws, ate_draws = bootstrap_profits(y_te, t_te, arms_te, test_scores, requests)
    ate_point = float(y_te[t_te == 1].mean() - y_te[t_te == 0].mean())
    ate_train = float(y_tr[t_tr == 1].mean() - y_tr[t_tr == 0].mean())

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_curves(test, test_scores, kstar, args.out_dir / "profit_curves.png")

    # Sensitivity arrays for the headline model.
    diff_head = np.zeros((len(MARGINS), len(COSTS)))
    flags = np.zeros_like(diff_head, dtype=bool)
    for i, mg in enumerate(MARGINS):
        for j, c in enumerate(COSTS):
            diff_head[i, j] = points[(HEADLINE, mg, c)] - points[("all", mg, c)]
            flags[i, j] = sig(draws[(HEADLINE, mg, c)], draws[("all", mg, c)]) != 0
    plot_sensitivity(diff_head, flags, args.out_dir / "sensitivity.png")

    # ---------------------------------- summary.md ----------------------------------
    p, d = points, draws
    pall, dall = p[("base", "all")], d[("base", "all")]
    pnone, dnone = p[("base", "none")], d[("base", "none")]
    pres, dres = p[("base", RESPONSE)], d[("base", RESPONSE)]
    L: list[str] = ["# Phase 4 Summary: From Scores to a Targeting Decision", ""]
    L += [
        "## Assumptions (not estimated from data)",
        "",
        f"- **Margin = {BASE_MARGIN} ({ASSUME})**: fraction of observed `spend` that is profit.",
        f"- **Cost per contact = ${BASE_COST:.2f} ({ASSUME})**: dollars per email sent.",
        f"- Sensitivity grid ({ASSUME}): margin in {list(MARGINS)}, "
        f"cost per contact in {[f'${c:.2f}' for c in COSTS]}.",
        "- Revenue is the observed `spend` column (dollars); no value per conversion is invented.",
        "- Every profit number below is *incremental* profit versus contacting no one, in "
        "dollars per 1,000 customers, and is conditional on the ASSUMPTION values stated "
        "for it.",
        "",
        "## Method",
        "",
        "- Split: same 70/30 arm-stratified split (seed 42) as Phases 2 and 3: "
        f"{len(train)} train, {len(test)} test rows. "
        "Treatment = any email vs No E-Mail (intent-to-treat).",
        "- Policy: contact the top fraction k of customers ranked by score; the rest get nothing.",
        "- Estimated incremental profit of a set S = `n_S * [margin * (mean spend treated in S - "
        "mean spend control in S) - cost]`, from the randomized difference in means within S; "
        "NaN (excluded) if S lacks treated or control rows.",
        f"- Out-of-fold scores: {N_FOLDS}-fold cross-fitting on TRAIN only, arm-stratified, seed "
        f"{CV_SEED}; each row is scored by a model that did not see it. Models: response model "
        "(Phase 2, treated rows only), S-, T-, X-, DR-learners and uplift forest, all on the "
        "conversion target with the Phase 2/3 hyperparameters.",
        "- k* = argmax of the train profit curve over k = 1%..100% (step 1%); k* = 0% if no "
        "fraction has positive estimated profit. k* is then applied once to the test scores. "
        "Test scores come from models refit on the full train set (Phase 3 did not save its "
        "scores, so they were refit with identical settings).",
        f"- Test CIs: {N_BOOT} arm-stratified bootstrap resamples of the test set, seed "
        f"{BOOT_SEED}, percentile 95% intervals, scores and k* fixed; the same resamples are "
        "used for every quantity so differences are paired.",
        f"- **Headline model: {HEADLINE}.** The S-learner was chosen as the headline model "
        "because it is the simplest learner and had the highest visit AUUC among the learners "
        "in Phase 3; on conversion no learner separated from random. Phase 3 results informed "
        "this choice, so it was not chosen blind of the data. All models are reported.",
        "",
        f"## Base case results ({ASSUME}: margin {BASE_MARGIN}, cost ${BASE_COST:.2f} per contact)",
        "",
        "Test incremental profit per 1,000 customers vs contacting no one, 95% bootstrap CI. "
        "Differences are paired.",
        "",
        "| Policy | k* (train) | Train est. profit/1,000 at k* | Test profit/1,000 "
        "| Diff vs target-all | Diff vs response model |",
        "|---|---:|---:|---|---|---|",
        f"| No contact | 0% | 0.0 | 0.0 | {fmt_diff(pnone, pall, dnone, dall)} | "
        f"{fmt_diff(pnone, pres, dnone, dres)} |",
        f"| Target all | 100% | {train_all[RESPONSE]:.1f} | {fmt_ci(pall, dall)} | 0 (reference) | "
        f"{fmt_diff(pall, pres, dall, dres)} |",
    ]
    for m in MODEL_NAMES:
        key = ("base", m)
        tag = f"**{m} (headline)**" if m == HEADLINE else m
        vs_resp = "0 (reference)" if m == RESPONSE else fmt_diff(p[key], pres, d[key], dres)
        L.append(
            f"| {tag} | {pct(kstar[m])} | {base[m].profit_at_k_star:.1f} | "
            f"{fmt_ci(p[key], d[key])} | {fmt_diff(p[key], pall, d[key], dall)} | {vs_resp} |"
        )
    lo_n, hi_n = percentile_ci(dall - dnone)
    L += [
        "",
        f"(a) model vs target-all, (b) model vs response model, (c) target-all vs no contact: "
        f"{pall - pnone:+.1f} [{lo_n:+.1f}, {hi_n:+.1f}] dollars per 1,000 customers.",
        "",
        "## Break-even cost of target-all",
        "",
        "Target-all stops being profitable when cost per contact exceeds `margin * ATE(spend)`. "
        f"Test ATE on spend = ${ate_point:.4f} per customer "
        f"[{percentile_ci(ate_draws)[0]:.4f}, {percentile_ci(ate_draws)[1]:.4f}] "
        f"(train ATE ${ate_train:.4f}).",
        "",
        f"| Margin ({ASSUME}) | Break-even cost per contact ($) |",
        "|---:|---|",
    ]
    for mg in MARGINS:
        lo_b, hi_b = percentile_ci(mg * ate_draws)
        L.append(f"| {mg:.1f} | {mg * ate_point:.4f} [{lo_b:.4f}, {hi_b:.4f}] |")
    be = BASE_MARGIN * ate_point
    L += [
        "",
        f"Base case: break-even cost = ${be:.4f} per contact; the assumed ${BASE_COST:.2f} is "
        f"{'above' if be < BASE_COST else 'below'} it.",
        "",
        f"## Sensitivity grid ({ASSUME}: margin x cost)",
        "",
        f"Each cell: train-chosen k* / test profit per 1,000 customers minus target-all "
        f"(point estimate; `*` = paired 95% CI of the difference excludes 0). Target-all test "
        f"profit per 1,000 is in the last block. Cells use the {ASSUME} values in the row and "
        "column headers.",
        "",
    ]
    hdr = "| Margin \\ Cost | " + " | ".join(f"${c:.2f}" for c in COSTS) + " |"
    sep = "|---|" + "---|" * len(COSTS)
    cell_class: dict[tuple[str, float, float], int] = {}
    for m in (HEADLINE, RESPONSE):
        L += [f"**{m}**", "", hdr, sep]
        for mg in MARGINS:
            row = []
            for c in COSTS:
                s = sig(d[(m, mg, c)], d[("all", mg, c)])
                cell_class[(m, mg, c)] = s
                dv = p[(m, mg, c)] - p[("all", mg, c)]
                row.append(f"{pct(choices[(m, mg, c)].k_star)} / {dv:+.1f}{'*' if s else ''}")
            L.append(f"| {mg:.1f} | " + " | ".join(row) + " |")
        L.append("")
    L += ["**Target-all test profit per 1,000 customers**", "", hdr, sep]
    for mg in MARGINS:
        L.append(f"| {mg:.1f} | " + " | ".join(f"{p[('all', mg, c)]:.1f}" for c in COSTS) + " |")
    L += ["", "![Sensitivity: headline minus target-all](sensitivity.png)", ""]
    if (diff_head >= 0).all():
        nonneg = "All point estimates are non-negative, but this should not be read as"
    else:
        nonneg = "Some point estimates are negative; in any case this should not be read as"
    L += [
        "Cells marked * are those where the paired CI excludes 0. "
        f"{nonneg} a robust advantage: k* was chosen on train and the S-learner curve has a "
        "spike near 97%.",
        "",
    ]

    # ---- Findings from the numbers ----
    F: list[str] = []
    s_all_none = sig(dall, dnone)
    F.append(
        f"- Base case, target-all vs no contact: {pall - pnone:+.1f} [{lo_n:+.1f}, {hi_n:+.1f}] "
        f"dollars per 1,000 customers; "
        + (
            "the CI excludes 0 (emailing everyone beats emailing no one under these ASSUMPTIONS)."
            if s_all_none > 0
            else "the CI excludes 0 on the negative side (emailing everyone loses money)."
            if s_all_none < 0
            else "the CI includes 0."
        )
    )
    for m in MODEL_NAMES:
        key = ("base", m)
        sa, sr = sig(d[key], dall), sig(d[key], dres)
        parts = [
            f"k* = {pct(kstar[m])}",
            f"test profit {fmt_ci(p[key], d[key])}",
            "vs target-all "
            + (
                "above (CI excludes 0)"
                if sa > 0
                else "below (CI excludes 0)"
                if sa < 0
                else f"not distinguishable ({p[key] - pall:+.1f})"
            ),
        ]
        if m != RESPONSE:
            parts.append(
                "vs response model "
                + (
                    "above (CI excludes 0)"
                    if sr > 0
                    else "below (CI excludes 0)"
                    if sr < 0
                    else f"not distinguishable ({p[key] - pres:+.1f})"
                )
            )
        F.append(f"- {m}: " + "; ".join(parts) + ".")
    pos = [m for m in MODEL_NAMES if kstar[m] > 0]
    over = [m for m in pos if base[m].profit_at_k_star > p[("base", m)]]
    gap_all = train_all[RESPONSE] - pall
    ate_gap = BASE_MARGIN * (ate_train - ate_point) * 1000
    extras = {m: base[m].profit_at_k_star - p[("base", m)] - gap_all for m in pos if kstar[m] < 1}
    if pos:
        F.append(
            f"- Train-estimated profit at k* exceeded test profit for {len(over)} of {len(pos)} "
            "models with k* > 0 (model: train estimate vs test, dollars per 1,000): "
            + "; ".join(f"{m} {base[m].profit_at_k_star:.1f} vs {p[('base', m)]:.1f}" for m in over)
            + "."
        )
        F.append(
            "- Most of this gap is a train/test difference in the average effect, not selection: "
            f"target-all, which involves no selection, shows the same gap (train "
            f"{train_all[RESPONSE]:.1f} vs test {pall:.1f}, difference {gap_all:+.1f}). Train ATE "
            f"on spend is ${ate_train:.4f} vs test ${ate_point:.4f}; margin * (train ATE - test "
            f"ATE) * 1000 = {ate_gap:+.1f}, which reproduces that gap."
        )
        if extras:
            small = max(abs(v) for v in extras.values()) < 0.5 * abs(gap_all)
            mixed = any(v < 0 for v in extras.values()) and any(v > 0 for v in extras.values())
            verdict = (
                "These extra gaps are small relative to the ATE-driven gap"
                + (" and not consistently positive" if mixed else "")
                if small
                else "These extra gaps are not small relative to the ATE-driven gap"
            )
            F.append(
                "- Extra gap beyond the ATE difference (model's train-test gap minus target-all's "
                "gap; only this part can be selection optimism, dollars per 1,000): "
                + "; ".join(f"{m} {v:+.1f}" for m, v in extras.items())
                + f". {verdict}. Models with k* = 100% have no extra gap by construction. "
                "The test number is the one to quote."
            )
    same = [m for m in ("T-learner", "X-learner", "DR-learner") if kstar[m] == 1.0]
    if same:
        F.append(
            f"- {', '.join(same)} chose k* = 100%, so they equal target-all and are not "
            "independent evidence."
        )
    gain_cells = [(mg, c) for mg in MARGINS for c in COSTS if cell_class[(HEADLINE, mg, c)] > 0]
    for mg, c in gain_cells:
        loses = p[("all", mg, c)] < 0
        kc = choices[(HEADLINE, mg, c)].k_star
        how = (
            "not contacting anyone"
            if kc == 0
            else f"contacting almost no one (train k* = {pct(kc)})"
        )
        F.append(
            f"- Headline gain over target-all has a CI excluding 0 at (margin {mg}, ${c:.2f}): "
            f"{p[(HEADLINE, mg, c)] - p[('all', mg, c)]:+.1f} per 1,000 "
            f"(train k* = {pct(kc)}). Target-all "
            + (
                f"loses money in this cell ({p[('all', mg, c)]:.1f} per 1,000), so the gain comes "
                f"from {how}."
                if loses
                else f"is profitable in this cell ({p[('all', mg, c)]:.1f} per 1,000), so the "
                "gain is not explained by avoiding a loss."
            )
        )
    neg_cells = [
        (mg, c)
        for mg in MARGINS
        for c in COSTS
        if choices[(HEADLINE, mg, c)].k_star > 0 and p[(HEADLINE, mg, c)] < 0
    ]
    if neg_cells:
        F.append(
            f"- {HEADLINE} cells with train k* > 0 but negative test profit (margin, cost: k*, "
            "test profit per 1,000): "
            + "; ".join(
                f"({mg}, ${c:.2f}): {pct(choices[(HEADLINE, mg, c)].k_star)}, "
                f"{p[(HEADLINE, mg, c)]:.1f}"
                for mg, c in neg_cells
            )
            + ". A train-chosen policy can lose money on test when the train and test average "
            "effects differ."
        )
    else:
        F.append(f"- No {HEADLINE} cell with train k* > 0 has negative test profit in this grid.")
    F.append(
        f"- Break-even cost of target-all at base margin: ${be:.4f} per contact "
        f"[{percentile_ci(BASE_MARGIN * ate_draws)[0]:.4f}, "
        f"{percentile_ci(BASE_MARGIN * ate_draws)[1]:.4f}]."
    )
    for m in (HEADLINE, RESPONSE):
        beat = [(mg, c) for mg in MARGINS for c in COSTS if cell_class[(m, mg, c)] > 0]
        lose = [(mg, c) for mg in MARGINS for c in COSTS if cell_class[(m, mg, c)] < 0]
        unprof = [(mg, c) for mg in MARGINS for c in COSTS if p[("all", mg, c)] < 0]
        fmt_cells = lambda cells: ", ".join(f"(m={a}, ${b:.2f})" for a, b in cells) or "none"  # noqa: E731
        F.append(
            f"- Grid, {m} vs target-all: beats it with CI excluding 0 in: {fmt_cells(beat)}. "
            f"Is beaten by it with CI excluding 0 in: {fmt_cells(lose)}."
        )
        if m == HEADLINE:
            F.append(
                f"- Grid cells where target-all itself has negative test profit (point "
                f"estimate): {fmt_cells(unprof)}. There the best policy is to contact no one, "
                "and any model whose train k* is 0% looks 'better' than target-all only because "
                "it declines to contact."
            )
    beat_h = [(mg, c) for mg in MARGINS for c in COSTS if cell_class[(HEADLINE, mg, c)] > 0]
    unprof_cells = {(mg, c) for mg in MARGINS for c in COSTS if p[("all", mg, c)] < 0}
    real_h = [cell for cell in beat_h if cell not in unprof_cells]
    if not real_h:
        F.append(
            f"- No cell where target-all is profitable has {HEADLINE} beating it with a CI "
            "excluding 0: where emailing everyone makes money, targeting a fraction does not "
            "reliably add to it in this grid."
        )
    else:
        F.append(
            f"- {HEADLINE} beats a profitable target-all with a CI excluding 0 in "
            + ", ".join(f"(m={a}, ${b:.2f})" for a, b in real_h)
            + "."
        )
    L += ["## Findings (from the numbers above)", "", *F, ""]
    L += [
        "## Limitations",
        "",
        "- Spend is heavy-tailed (most customers spend 0; a few spend a lot), so difference-in-"
        "means profit estimates and their bootstrap CIs are noisy and driven by a few customers.",
        "- Margin and cost per contact are ASSUMPTIONS, not data. All profit numbers depend on "
        "them; see the sensitivity grid and break-even cost.",
        "- Static data, no live feed: one historical experiment, one 70/30 split; nothing here "
        "tests how the policy would behave on future customers.",
        "- Intent-to-treat: the effect is of being sent an email, not of reading it; Hillstrom "
        "has no exposure flag.",
        "- The Mens and Womens email arms are pooled into one treatment, so the policy cannot "
        "choose which email to send.",
        "- Scores are trained on conversion, not spend, while profit is computed from spend; "
        "a model for spend or expected profit might rank differently.",
        "- k* is chosen on train only (out-of-fold scores) and evaluated once on test, but the "
        "headline model was chosen after seeing Phase 3 results, so that choice is not "
        "independent of the test set.",
        "- Bootstrap CIs resample the test set with fixed scores and fixed k*; they exclude "
        "model-fitting variability and the variability of the chosen k*.",
        "- Hillstrom is an email marketing experiment; the method is framed generally as 'who "
        "benefits from an intervention', and the dollar figures are specific to this dataset and "
        "the assumed margin and cost.",
        "- Multiple comparisons: six models and a 15-cell grid are examined without adjustment.",
        "",
        "![Test profit curves](profit_curves.png)",
        "",
    ]
    (args.out_dir / "summary.md").write_text("\n".join(L), encoding="utf-8")

    print(f"Base case ({ASSUME}: margin {BASE_MARGIN}, cost ${BASE_COST}) test profit per 1,000:")
    print(f"  No contact: 0.0 | Target all: {fmt_ci(pall, dall)}")
    for m in MODEL_NAMES:
        key = ("base", m)
        print(
            f"  {m}: k*={pct(kstar[m])} profit {fmt_ci(p[key], d[key])} "
            f"vs all {fmt_diff(p[key], pall, d[key], dall)}"
        )
    print(f"Break-even cost (base margin): {be:.4f}; test ATE spend {ate_point:.4f}")
    print(f"Wrote {args.out_dir / 'summary.md'}, profit_curves.png, sensitivity.png")


if __name__ == "__main__":
    main()
