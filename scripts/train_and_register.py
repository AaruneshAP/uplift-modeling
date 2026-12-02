"""Train S-learners, register champions in MLflow, and export LightGBM boosters."""

from __future__ import annotations

import argparse
from pathlib import Path

from uplift.config import load_config
from uplift.data import load_hillstrom
from uplift.registry import current_git_commit, is_git_dirty, train_log_register_export


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train S-learner models, register in MLflow, and export champion boosters."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/phase1.yaml"))
    parser.add_argument("--tracking-db", type=Path, default=Path("mlflow.db"))
    parser.add_argument("--artifact-dir", type=Path, default=Path("mlartifacts"))
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    return parser.parse_args()


def main() -> None:
    """Run training, MLflow registration, and champion export."""
    args = parse_args()
    config = load_config(args.config)
    df = load_hillstrom(config.raw_data_path, verbose=False)

    results = train_log_register_export(
        df=df,
        raw_data_path=config.raw_data_path,
        tracking_db=args.tracking_db,
        artifact_dir=args.artifact_dir,
        models_dir=args.models_dir,
    )

    print(f"Git lineage: commit={current_git_commit()}, git_dirty={is_git_dirty()}")
    for res in results:
        print(
            f"[{res.target}] registered={res.registered_model_name} "
            f"version={res.version} alias={res.alias} run_id={res.run_id}"
        )
        print(f"  export_dir: {res.export_dir}")
        for metric_name, val in res.metrics.items():
            print(f"  {metric_name}: {val:.6f}")


if __name__ == "__main__":
    main()
