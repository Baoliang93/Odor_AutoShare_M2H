#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--splits", nargs="*")
    parser.add_argument("--seeds", nargs="*", type=int)
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    result_dir = Path(args.results_dir) if args.results_dir else Path(config["data"]["results_dir"])
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    models = args.models or (config["smoke"]["models"] if args.smoke else config["experiments"]["models"])
    splits = args.splits or (config["smoke"]["splits"] if args.smoke else config["splits"]["names"])
    seeds = args.seeds or (config["smoke"]["seeds"] if args.smoke else config["training"]["seeds"])
    metrics = pd.read_csv(result_dir / "metrics.csv")
    metadata = pd.read_csv(result_dir / "model_metadata.csv")
    expected = {(s, int(seed), m) for s in splits for seed in seeds for m in models}
    observed = set(metrics[["split_name", "seed", "model"]].itertuples(index=False, name=None))
    checks = {
        "complete_grid": observed == expected,
        "metadata_complete": set(metadata[["split_name", "seed", "model"]].itertuples(index=False, name=None)) == expected,
        "metrics_finite": bool(np.isfinite(metrics[["auprc", "auroc", "mcc", "balanced_accuracy", "brier"]]).all().all()),
        "outer_splits_pass": True,
        "predictions_valid": True,
        "same_policy_for_auto_controls": True,
        "shuffles_changed_labels": True,
        "summary_exists": (result_dir / "summary.md").exists(),
    }
    run_audit = json.loads((result_dir / "run_audit.json").read_text(encoding="utf-8"))
    checks["outer_splits_pass"] = all(x["all_invariants_pass"] for x in run_audit["splits"].values())
    for split in splits:
        for seed in seeds:
            pred = pd.read_csv(result_dir / "predictions" / f"{split}__seed{seed}.csv")
            cols = [f"probability::{m}" for m in models]
            checks["predictions_valid"] &= set(cols).issubset(pred.columns) and bool(np.isfinite(pred[cols]).all().all())
        control_sets = [
            [m for m in ("autoshare_v2", "v2_no_mouse", "v2_within_shuffle", "v2_global_shuffle") if m in models],
            [m for m in ("fixed_tm5_real", "fixed_tm5_no_mouse", "fixed_tm5_within_shuffle", "fixed_tm5_global_shuffle") if m in models],
        ]
        for controls in control_sets:
            if len(controls) > 1:
                for seed in seeds:
                    policies = [json.loads((result_dir / "policies" / f"{split}__{m}__seed{seed}.json").read_text()) for m in controls]
                    checks["same_policy_for_auto_controls"] &= all(x == policies[0] for x in policies[1:])
    shuffle_names = ("v2_within_shuffle", "v2_global_shuffle", "fixed_tm5_within_shuffle", "fixed_tm5_global_shuffle")
    shuffle_rows = metadata[metadata.model.isin([m for m in shuffle_names if m in models])]
    if len(shuffle_rows):
        checks["shuffles_changed_labels"] = bool(shuffle_rows.shuffle_changed_rows.gt(0).all())
    report = {"mode": "smoke" if args.smoke else "full", "checks": checks, "all_checks_pass": bool(all(checks.values()))}
    (result_dir / "logic_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["all_checks_pass"]:
        raise SystemExit(f"Audit failed: {[k for k, v in checks.items() if not v]}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
