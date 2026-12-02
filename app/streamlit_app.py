"""Interactive Streamlit demo presenting aggregated Hillstrom uplift evaluation results."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from profit_calc import profit_curve_from_inputs, profit_per_1000  # noqa: E402

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
MODEL_ORDER = [
    "Response model",
    "S-learner",
    "T-learner",
    "X-learner",
    "DR-learner",
    "Uplift forest",
]


@st.cache_data
def load_assets() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load precomputed aggregate assets from app/assets/."""
    qini_df = pd.read_csv(ASSETS_DIR / "qini_curves.csv")
    profit_df = pd.read_csv(ASSETS_DIR / "profit_inputs.csv")
    headline = json.loads((ASSETS_DIR / "headline.json").read_text(encoding="utf-8"))
    return qini_df, profit_df, headline


def md_escape(text: str) -> str:
    """Escape literal dollar signs so Streamlit Markdown does not parse them as LaTeX."""
    return text.replace(r"\$", "$").replace("$", r"\$")


def usd(amount: float, digits: int = 1, signed: bool = False) -> str:
    """Format a dollar amount with an escaped ``\\$`` prefix for Streamlit Markdown."""
    sign = "-" if amount < 0 else ("+" if signed else "")
    return rf"{sign}\${abs(amount):.{digits}f}"


def plain_usd(amount: float, digits: int = 1) -> str:
    """Format a plain-text dollar metric value with sign before ``$`` and no backslash."""
    sign = "-" if amount < 0 else ""
    return f"{sign}${abs(amount):.{digits}f}"


def _fmt_ci(val: float, lo: float, hi: float, digits: int = 1, prefix: str = "") -> str:
    return f"{prefix}{val:.{digits}f} [{prefix}{lo:.{digits}f}, {prefix}{hi:.{digits}f}]"


def render_overview(headline: dict) -> None:
    """Render Tab 1: Overview."""
    st.subheader("The Decision Question")
    st.write(
        "Given an email campaign (Mens or Womens email pooled vs. No E-Mail, intent-to-treat), "
        "**who benefits incrementally from receiving an email**, and **which fraction of customers "
        "should we contact** instead of emailing everyone?"
    )

    bc = headline["base_case"]
    assump = headline["assumptions"]
    ta = bc["target_all"]
    sl = bc["s_learner"]
    rm = bc["response_model"]

    st.info(
        md_escape(
            f"**Honest headline (test set n = {headline['test_n']:,}; ASSUMPTION: margin = "
            f"{assump['margin']}, cost = {usd(assump['cost_per_contact'], 2)}/contact):**\n\n"
            f"- **Target-all** delivers **{usd(ta['test_profit_per_1000'])}** per 1,000 "
            f"customers (95% CI **[{usd(ta['ci_low'])}, {usd(ta['ci_high'])}]**).\n"
            "- **Selective targeting models do not reliably improve on emailing everyone:** "
            f"the headline **S-learner** (train-chosen k* = {sl['k_star_pct']}%) gets "
            f"**{usd(sl['test_profit_per_1000'])}** "
            f"([{usd(sl['ci_low'])}, {usd(sl['ci_high'])}]), "
            f"a paired difference of **{sl['diff_vs_target_all']:+.1f}** "
            f"([{sl['diff_vs_target_all_ci_low']:+.1f}, "
            f"{sl['diff_vs_target_all_ci_high']:+.1f}]) "
            f"vs. target-all (CI includes 0); **Response model** (k* = {rm['k_star_pct']}%) gets "
            f"**{usd(rm['test_profit_per_1000'])}** "
            f"([{usd(rm['ci_low'])}, {usd(rm['ci_high'])}]), "
            f"a paired difference of **{rm['diff_vs_target_all']:+.1f}** "
            f"([{rm['diff_vs_target_all_ci_low']:+.1f}, "
            f"{rm['diff_vs_target_all_ci_high']:+.1f}]) vs. target-all.\n"
            "- **Conversion ranking is not distinguishable from random** on the test set (every "
            "model's conversion AUUC 95% CI spans 0).\n"
            "- **Visit ranking is better than random** (AUUC 95% CI excludes 0 for five of six "
            "models), though uplift learners do not reliably beat the treated-only response model."
        )
    )

    c1, c2, c3 = st.columns(3)
    conv = headline["test_ate"]["conversion"]
    visit = headline["test_ate"]["visit"]
    spend = headline["test_ate"]["spend"]
    c1.metric(
        "Test Conversion ATE",
        f"{conv['ate']:.5f}",
        f"95% CI [{conv['ci_low']:.5f}, {conv['ci_high']:.5f}]",
        delta_color="off",
        delta_arrow="off",
    )
    c2.metric(
        "Test Visit ATE",
        f"{visit['ate']:.5f}",
        f"95% CI [{visit['ci_low']:.5f}, {visit['ci_high']:.5f}]",
        delta_color="off",
        delta_arrow="off",
    )
    c3.metric(
        md_escape("Test Spend ATE ($)"),
        plain_usd(spend["ate"], 4),
        f"95% CI [{spend['ci_low']:.4f}, {spend['ci_high']:.4f}]",
        delta_color="off",
        delta_arrow="off",
    )

    st.markdown("#### Split-Seed Stability (Phase 5: Seeds 0..9 ATE Ranges)")
    seed_rows = [
        {
            "Target": target,
            "Seeds": stats["seeds"],
            "Seed 42 Test ATE": f"{headline['test_ate'][target]['ate']:.5f}",
            "Seeds 0..9 Mean": f"{stats['mean']:.5f}",
            "Seeds 0..9 Range": f"[{stats['min']:.5f}, {stats['max']:.5f}]",
        }
        for target, stats in headline["seed_0_9_ate_ranges"].items()
    ]
    st.dataframe(pd.DataFrame(seed_rows), width="stretch", hide_index=True)


def render_qini_tab(qini_df: pd.DataFrame, headline: dict) -> None:
    """Render Tab 2: Qini curves."""
    st.subheader("Cumulative Qini Curves (Test Set, n = 19,200)")
    col1, col2 = st.columns([1, 3])
    with col1:
        target = st.selectbox("Outcome target", ["conversion", "visit"], key="qini_target")
    with col2:
        selected_models = st.multiselect(
            "Models to display",
            options=MODEL_ORDER,
            default=MODEL_ORDER,
            key="qini_models",
        )

    sub = qini_df[(qini_df["target"] == target) & (qini_df["model"].isin(selected_models))].copy()
    # Compute random-targeting baseline dynamically: q * Qini(1)
    target_all_rows = qini_df[(qini_df["target"] == target) & (qini_df["q"] == 1.0)]
    qini_at_1 = float(target_all_rows["qini"].iloc[0])
    q_grid = sorted(qini_df["q"].unique())
    random_df = pd.DataFrame(
        {
            "target": target,
            "model": "Random targeting",
            "q": q_grid,
            "qini": [float(q) * qini_at_1 for q in q_grid],
        }
    )

    if selected_models:
        plot_df = pd.concat([sub, random_df], ignore_index=True)
        model_chart = (
            alt.Chart(plot_df[plot_df["model"] != "Random targeting"])
            .mark_line(strokeWidth=2.2)
            .encode(
                x=alt.X("q:Q", title="Fraction of test set targeted (q)"),
                y=alt.Y("qini:Q", title="Incremental outcomes (Qini)"),
                color=alt.Color("model:N", title="Model"),
                tooltip=[
                    "model:N",
                    alt.Tooltip("q:Q", format=".2f"),
                    alt.Tooltip("qini:Q", format=".2f"),
                ],
            )
        )
        rand_chart = (
            alt.Chart(plot_df[plot_df["model"] == "Random targeting"])
            .mark_line(strokeDash=[6, 4], color="#888888", strokeWidth=1.8)
            .encode(
                x="q:Q",
                y="qini:Q",
                tooltip=[alt.Tooltip("q:Q", format=".2f"), alt.Tooltip("qini:Q", format=".2f")],
            )
        )
        st.altair_chart((model_chart + rand_chart).properties(height=420), width="stretch")
    else:
        st.warning("Select at least one model to plot Qini curves alongside random targeting.")

    st.caption(
        "Dashed grey line shows random targeting `q * Qini(1)`. Higher curve above random "
        "indicates better incremental outcome concentration; conversion curves hug random closely."
    )

    auuc_rows = [
        {
            "Model": m,
            "AUUC": f"{headline['auuc'][target][m]['auuc']:.5f}",
            "95% Bootstrap CI": (
                f"[{headline['auuc'][target][m]['ci_low']:.5f}, "
                f"{headline['auuc'][target][m]['ci_high']:.5f}]"
            ),
        }
        for m in MODEL_ORDER
    ]
    st.dataframe(pd.DataFrame(auuc_rows), width="stretch", hide_index=True)


def render_profit_tab(profit_df: pd.DataFrame, headline: dict) -> None:
    """Render Tab 3: Profit simulator."""
    st.subheader("Interactive Profit Simulator (Conversion-Ranked Test Set)")
    bc = headline["base_case"]
    ta = bc["target_all"]
    sl = bc["s_learner"]
    assump = headline["assumptions"]

    st.warning(
        md_escape(
            "**Uncertainty warning:** All values below are **point estimates** from one historical "
            "test split (`n = 19,200`) over heavy-tailed `spend`, with wide bootstrap confidence "
            "intervals. Under the Phase 4 base-case ASSUMPTION values "
            f"(margin = {assump['margin']}, cost = {usd(assump['cost_per_contact'], 2)}/contact): "
            f"Target-all = **{usd(ta['test_profit_per_1000'])}** per 1,000 "
            f"(95% CI **[{usd(ta['ci_low'])}, {usd(ta['ci_high'])}]**), and S-learner at k* = "
            f"{sl['k_star_pct']}% = **{usd(sl['test_profit_per_1000'])}** "
            f"(95% CI **[{usd(sl['ci_low'])}, {usd(sl['ci_high'])}]**, difference vs. target-all "
            "not distinguishable from zero)."
        )
    )

    col_a, col_b = st.columns(2)
    with col_a:
        margin = st.slider(
            "Margin (ASSUMPTION: fraction of spend that is profit)",
            min_value=0.1,
            max_value=1.0,
            value=0.5,
            step=0.05,
            key="margin_slider",
        )
        cost = st.slider(
            md_escape("Cost per contact in $ (ASSUMPTION: dollars per email)"),
            min_value=0.0,
            max_value=0.60,
            value=0.05,
            step=0.01,
            key="cost_slider",
        )
    with col_b:
        k_pct = st.slider(
            "Targeting fraction (%)",
            min_value=0,
            max_value=100,
            value=97,
            step=1,
            key="fraction_slider",
        )
        model = st.selectbox(
            "Model (ranks test customers by conversion score)",
            options=MODEL_ORDER,
            index=MODEL_ORDER.index("S-learner"),
            key="profit_model_select",
        )

    model_inputs = profit_df[profit_df["model"] == model]
    curve_df = profit_curve_from_inputs(model_inputs, margin=margin, cost=cost)
    chosen_profit = profit_per_1000(model_inputs, k_pct=k_pct, margin=margin, cost=cost)
    target_all_profit = profit_per_1000(model_inputs, k_pct=100, margin=margin, cost=cost)
    spend_ate = float(headline["test_ate"]["spend"]["ate"])
    breakeven_cost = margin * spend_ate

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        f"Chosen ({k_pct}%) Profit / 1,000",
        plain_usd(chosen_profit) if pd.notna(chosen_profit) else "NaN",
        "ASSUMPTION margin & cost",
        delta_color="off",
        delta_arrow="off",
    )
    m2.metric(
        "Target-All (100%) / 1,000",
        plain_usd(target_all_profit),
        "ASSUMPTION margin & cost",
        delta_color="off",
        delta_arrow="off",
    )
    m3.metric(
        "No Contact (0%) / 1,000",
        "$0.0",
        "Reference",
        delta_color="off",
        delta_arrow="off",
    )
    m4.metric(
        "Break-even cost per contact",
        plain_usd(breakeven_cost, 4),
        "Below cost" if cost > breakeven_cost else "Profitable vs 0 on avg",
        delta_color="off",
        delta_arrow="off",
        help=md_escape(
            f"Break-even cost = ASSUMPTION margin ({margin:.2f}) x test spend ATE "
            f"({usd(spend_ate, 4)}) = {usd(breakeven_cost, 4)} per contact."
        ),
    )

    markers_df = pd.DataFrame(
        [
            {"k_pct": 0, "profit_per_1000": 0.0, "Policy": "No contact (0%)"},
            {"k_pct": 100, "profit_per_1000": target_all_profit, "Policy": "Target all (100%)"},
            {"k_pct": k_pct, "profit_per_1000": chosen_profit, "Policy": f"Chosen ({k_pct}%)"},
        ]
    ).dropna(subset=["profit_per_1000"])

    line_chart = (
        alt.Chart(curve_df.dropna(subset=["profit_per_1000"]))
        .mark_line(color="#4c78a8", strokeWidth=2.3)
        .encode(
            x=alt.X("k_pct:Q", title="Fraction of test customers targeted (%)"),
            y=alt.Y(
                "profit_per_1000:Q",
                title="Profit per 1,000 customers ($, assumed margin and cost)",
            ),
            tooltip=[
                alt.Tooltip("k_pct:Q", title="Targeted %"),
                alt.Tooltip("profit_per_1000:Q", title="Profit / 1,000 ($)", format=".1f"),
            ],
        )
    )
    zero_rule = (
        alt.Chart(pd.DataFrame({"y": [0.0]}))
        .mark_rule(color="#888888", strokeDash=[4, 4])
        .encode(y="y:Q")
    )
    points_chart = (
        alt.Chart(markers_df)
        .mark_point(size=120, filled=True)
        .encode(
            x="k_pct:Q",
            y="profit_per_1000:Q",
            color=alt.Color("Policy:N", title="Reference markers"),
            shape=alt.Shape("Policy:N", title="Reference markers"),
            tooltip=["Policy:N", "k_pct:Q", alt.Tooltip("profit_per_1000:Q", format=".1f")],
        )
    )
    st.altair_chart(
        (zero_rule + line_chart + points_chart).properties(height=420),
        width="stretch",
    )

    st.caption(
        md_escape(
            f"Formula: 1,000 x [margin (ASSUMPTION = {margin:.2f}) x (mean treated spend - mean "
            f"control spend) - cost (ASSUMPTION = {usd(cost, 2)})] x n_targeted / n_test. "
            f"Break-even cost = ASSUMPTION margin ({margin:.2f}) x test spend ATE "
            f"({usd(spend_ate, 4)}) = {usd(breakeven_cost, 4)} per contact."
        )
    )


def render_limitations_tab() -> None:
    """Render Tab 4: Limitations and data."""
    st.subheader("Limitations and Dataset Attribution")
    st.markdown(
        "\n".join(
            [
                "- **Static historical experiment:** Results come from a single two-week email "
                "campaign split once (70% train / 30% test, seed 42). There is no live traffic "
                "feed or temporal holdout.",
                "- **Intent-to-treat (ITT):** Hillstrom records whether an email was sent, not "
                "whether it was opened or read. Additionally, Mens and Womens email arms are "
                "pooled into any email vs. No E-Mail here.",
                "- **Assumed margin and cost per contact:** Neither profit margin nor email "
                "sending cost exists in the dataset; every dollar figure in the simulator "
                "depends directly on those two user-supplied **ASSUMPTION** inputs.",
                "- **One dataset and heavy-tailed spend:** Spend is zero-inflated and "
                "heavy-tailed, producing wide bootstrap confidence intervals. Rankings were "
                "trained on binary `conversion`, whereas profit evaluates `spend`.",
                "- **Aggregate-only demo:** This app loads only pre-aggregated summary files "
                "from `app/assets/` and performs no model training or individual customer scoring.",
                "",
                "### Dataset Citation & Terms",
                '- **Citation:** Hillstrom, *"The MineThatData E-Mail Analytics And Data Mining '
                'Challenge"*, 2008, `blog.minethatdata.com`.',
                "- **Data availability:** The raw Hillstrom dataset is not included in this "
                "repository or app, and readers should check the publisher's terms before reuse.",
                "- **Scope:** No Criteo data was used in this repository or application.",
            ]
        )
    )


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(page_title="Hillstrom Uplift Modeling Demo", layout="wide")
    st.title("Causal Uplift Modeling — Hillstrom Email Experiment")
    st.caption("Static aggregate evaluation demo (no raw customer rows, no live scoring).")

    qini_df, profit_df, headline = load_assets()
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Overview", "Qini curves", "Profit simulator", "Limitations and data"]
    )
    with tab1:
        render_overview(headline)
    with tab2:
        render_qini_tab(qini_df, headline)
    with tab3:
        render_profit_tab(profit_df, headline)
    with tab4:
        render_limitations_tab()


if __name__ == "__main__":
    main()
