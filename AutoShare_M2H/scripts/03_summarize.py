#!/usr/bin/env python
from __future__ import annotations

import json
import argparse
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=None)
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    result_dir = Path(args.results_dir) if args.results_dir else Path(config["data"]["results_dir"])
    if not result_dir.is_absolute():
        result_dir = ROOT / result_dir
    metrics = pd.read_csv(result_dir / "metrics.csv")
    bootstrap = pd.read_csv(result_dir / "paired_bootstrap.csv")
    summary = metrics.groupby(["split_name", "model"], as_index=False).agg(
        seeds=("seed", "nunique"), auprc=("auprc", "mean"), auroc=("auroc", "mean"),
        mcc=("mcc", "mean"), brier=("brier", "mean"),
    )
    for baseline in ("human_only", "naive_pool"):
        values = summary[summary.model.eq(baseline)][["split_name", "auprc"]].rename(columns={"auprc": f"{baseline}_auprc"})
        summary = summary.merge(values, on="split_name", how="left")
        summary[f"delta_auprc_vs_{baseline}"] = summary.auprc - summary[f"{baseline}_auprc"]
    summary.to_csv(result_dir / "metrics_aggregate.csv", index=False)

    rows = []
    for path in sorted((result_dir / "policies").glob("*__autoshare_v2.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if "fold_probabilities" not in record:
            continue
        for module, mean, votes, selected in zip(
            record["policy"]["modules"], record["mean_probabilities"], record["votes"], record["policy"]["selected"]
        ):
            rows.append({"split_name": record["split_name"], "module": module, "mean_probability": mean, "votes": votes, "selected": selected})
    modules = pd.DataFrame(rows)
    modules.to_csv(result_dir / "module_sharing.csv", index=False)
    lines = [
        "# AutoShare-OR v2 summary", "",
        "All metrics are computed on held-out human pairs. The 15 gates are dataset-global; no sample-level gate is used.", "",
        "## Predictive performance", "", summary.to_markdown(index=False, floatfmt=".4f"), "",
        "## Counterfactual module consensus", "", modules.to_markdown(index=False, floatfmt=".4f") if len(modules) else "No discovered policy in this run.", "",
        "## Paired cluster bootstrap", "", bootstrap.to_markdown(index=False, floatfmt=".4f") if len(bootstrap) else "No comparisons.", "",
        "## Interpretation guardrails", "",
        "- A useful transfer result must exceed both Human-only and naive pooling.",
        "- Real mouse labels must beat the same fixed architecture with no mouse, within-molecule shuffle, and global shuffle.",
        "- The selected modules must recur across inner folds and should later be checked against independent structural evidence.",
    ]
    (result_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
