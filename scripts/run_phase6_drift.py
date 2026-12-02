"""Run Evidently data-drift checks on prepared Phase 6 CSVs in the drift venv.

Imports only the standard library, pandas, and evidently (never the ``uplift`` package).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import evidently
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run Evidently data-drift reports.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed/drift"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/phase6"))
    return parser.parse_args()


def _is_drifted(method: str, value: float, threshold: float) -> bool:
    """Determine drift status from Evidently's ValueDrift method name and threshold."""
    lower = method.lower()
    if "p_value" in lower or "p-value" in lower:
        return value < threshold
    return value >= threshold


def run_drift_comparison(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    html_path: Path,
) -> dict[str, object]:
    """Run Evidently DataDriftPreset, save HTML, and extract per-column drift metrics."""
    report = Report([DataDriftPreset()])
    snapshot = report.run(reference_data=reference_df, current_data=current_df)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(html_path))

    payload = snapshot.dict()
    drifted_count = 0.0
    drifted_share = 0.0
    columns: list[dict[str, object]] = []

    for metric in payload.get("metrics", []):
        cfg = metric.get("config", {})
        m_type = str(cfg.get("type", ""))
        val = metric.get("value")
        if m_type.endswith("DriftedColumnsCount") and isinstance(val, dict):
            drifted_count = float(val.get("count", 0.0))
            drifted_share = float(val.get("share", 0.0))
        elif m_type.endswith("ValueDrift"):
            col_name = str(cfg.get("column", ""))
            method = str(cfg.get("method", ""))
            threshold = float(cfg.get("threshold", 0.05))
            stat_val = float(val)
            columns.append(
                {
                    "column": col_name,
                    "method": method,
                    "threshold": threshold,
                    "value": stat_val,
                    "drifted": _is_drifted(method, stat_val, threshold),
                }
            )

    return {
        "drifted_count": int(round(drifted_count)),
        "total_columns": len(columns),
        "drifted_share": drifted_share,
        "columns": columns,
    }


def build_drift_summary_markdown(
    evidently_version: str,
    pandas_version: str,
    n_ref: int,
    n_test: int,
    n_shifted: int,
    test_res: dict[str, object],
    shift_res: dict[str, object],
) -> str:
    """Build reports/phase6/drift_summary.md strictly from observed Evidently metrics."""
    lines: list[str] = [
        "# Phase 6 Data Drift Summary (Evidently)",
        "",
        f"- **Evidently version**: `{evidently_version}` (running with `pandas=={pandas_version}`)",
        "- **Reference dataset**: `train` split features (`n = " + f"{n_ref:,}`)",
        "- **Comparison (a) — Test split**: `test` split features (`n = " + f"{n_test:,}`)",
        (
            "- **Comparison (b) — Simulated shift**: deliberately shifted copy of test features "
            f"(`n = {n_shifted:,}`; recency + 3 (capped at 12), history * 1.5, and 15% of ALL rows "
            "(sampled from non-Web rows) relabelled to channel = 'Web' (seed 42)) to verify the "
            "monitor detects drift."
        ),
        (
            "- **Scope caveat**: This report checks **input covariate drift only**. It does NOT "
            "measure whether the model's causal ranking quality (AUUC/uplift) has degraded."
        ),
        "",
        "## Overview",
        "",
        "| Comparison | Drifted Columns | Total Columns | Share of Drifted Columns |",
        "| --- | ---: | ---: | ---: |",
        (
            f"| (a) Reference vs Test (`current_test`) | {test_res['drifted_count']} | "
            f"{test_res['total_columns']} | {test_res['drifted_share']:.4f} |"
        ),
        (
            f"| (b) Reference vs Simulated Shift (`current_shifted`) | "
            f"{shift_res['drifted_count']} | {shift_res['total_columns']} | "
            f"{shift_res['drifted_share']:.4f} |"
        ),
        "",
        "## Per-Column Drift Results",
        "",
        "| Column | Test Name | Threshold | (a) Test Stat / p-val | (a) Drifted | "
        "(b) Shifted Stat / p-val | (b) Drifted |",
        "| --- | --- | ---: | ---: | :---: | ---: | :---: |",
    ]

    shift_by_col = {row["column"]: row for row in shift_res["columns"]}  # type: ignore[index]
    for row_a in test_res["columns"]:  # type: ignore[attr-defined]
        col = str(row_a["column"])
        row_b = shift_by_col[col]
        d_a = "YES" if row_a["drifted"] else "No"
        d_b = "YES" if row_b["drifted"] else "No"
        lines.append(
            f"| `{col}` | {row_a['method']} | {row_a['threshold']:.4f} | "
            f"{row_a['value']:.6f} | {d_a} | {row_b['value']:.6f} | {d_b} |"
        )

    drifted_a = [str(r["column"]) for r in test_res["columns"] if r["drifted"]]  # type: ignore[attr-defined]
    drifted_b = [str(r["column"]) for r in shift_res["columns"] if r["drifted"]]  # type: ignore[attr-defined]
    unflagged_b = [str(r["column"]) for r in shift_res["columns"] if not r["drifted"]]  # type: ignore[attr-defined]
    borderline_b = [
        r
        for r in shift_res["columns"]  # type: ignore[attr-defined]
        if r["drifted"]
        and float(r["threshold"]) > 0.0
        and abs(float(r["value"]) - float(r["threshold"])) <= 0.05 * float(r["threshold"])
    ]

    lines.extend(
        [
            "",
            "## Findings",
            "",
            (
                f"- **Baseline test split (a)**: `{test_res['drifted_count']}` of "
                f"`{test_res['total_columns']}` columns drifted "
                f"(share `{test_res['drifted_share']:.4f}`"
                + (f": {', '.join(f'`{c}`' for c in drifted_a)}" if drifted_a else "")
                + "), consistent with train and test coming from the same stratified RCT split."
            ),
            (
                f"- **Simulated shift (b)**: `{shift_res['drifted_count']}` of "
                f"`{shift_res['total_columns']}` columns drifted "
                f"(share `{shift_res['drifted_share']:.4f}`): "
                + (", ".join(f"`{c}`" for c in drifted_b) if drifted_b else "none")
                + ". Columns remaining below threshold (`0.1000`): "
                + (", ".join(f"`{c}`" for c in unflagged_b) if unflagged_b else "none")
                + "."
            ),
        ]
    )

    if borderline_b:
        borderline_parts = [
            f"`{r['column']}` (stat `{float(r['value']):.6f}` vs threshold "
            f"`{float(r['threshold']):.4f}`)"
            for r in borderline_b
        ]
        lines.append(
            "- **Borderline drift detections (within 5% of threshold)**: "
            + ", ".join(borderline_parts)
            + " — detection is borderline, i.e. this shift is near the monitor's detection limit."
        )

    lines.extend(
        [
            (
                "- **Causal monitoring caveat**: Detecting input drift does not establish whether "
                "CATE or ranking AUUC changed; evaluating causal uplift in production still "
                "requires a randomized holdout."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    """Load prepared drift CSVs and run Evidently comparisons."""
    args = parse_args()
    ref_df = pd.read_csv(args.input_dir / "reference.csv")
    test_df = pd.read_csv(args.input_dir / "current_test.csv")
    shifted_df = pd.read_csv(args.input_dir / "current_shifted.csv")

    test_res = run_drift_comparison(
        ref_df,
        test_df,
        args.out_dir / "drift_test.html",
    )
    shift_res = run_drift_comparison(
        ref_df,
        shifted_df,
        args.out_dir / "drift_shifted.html",
    )

    summary_md = build_drift_summary_markdown(
        evidently_version=evidently.__version__,
        pandas_version=pd.__version__,
        n_ref=len(ref_df),
        n_test=len(test_df),
        n_shifted=len(shifted_df),
        test_res=test_res,
        shift_res=shift_res,
    )
    summary_path = args.out_dir / "drift_summary.md"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(summary_md, encoding="utf-8")

    print(
        f"Test drift: {test_res['drifted_count']}/{test_res['total_columns']} "
        f"(share={test_res['drifted_share']:.4f})"
    )
    print(
        f"Simulated shift drift: {shift_res['drifted_count']}/{shift_res['total_columns']} "
        f"(share={shift_res['drifted_share']:.4f})"
    )
    print(f"Wrote {summary_path} and HTML reports in {args.out_dir}")


if __name__ == "__main__":
    main()
