#!/usr/bin/env python
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autoshare.biology import MODULE_NAMES
from autoshare.data import prepare_m2or


def main() -> None:
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    output_dir = ROOT / config["data"]["processed_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = prepare_m2or(ROOT / config["data"]["raw_dir"], config["features"]["receptor_cluster_similarity"])
    output = output_dir / "pairs_human_mouse.csv"
    frame.to_csv(output, index=False)
    valid = frame["regions_valid"].astype(bool)
    audit = {
        "rows": int(len(frame)),
        "rows_with_valid_modules": int(valid.sum()),
        "excluded_invalid_module_rows": int((~valid).sum()),
        "valid_module_fraction": float(valid.mean()),
        "candidate_modules": [name.lower() for name in MODULE_NAMES],
        "rows_by_species": frame.groupby("receptor_species").size().astype(int).to_dict(),
        "valid_rows_by_species": frame[valid].groupby("receptor_species").size().astype(int).to_dict(),
        "positives_by_species": frame[valid].groupby("receptor_species")["responsive"].sum().astype(int).to_dict(),
        "molecules_by_species": frame[valid].groupby("receptor_species")["main_compounds_id"].nunique().astype(int).to_dict(),
        "receptors_by_species": frame[valid].groupby("receptor_species")["main_receptors_id"].nunique().astype(int).to_dict(),
        "canonical_pairs_unique": bool(not frame.duplicated(["main_compounds_id", "main_receptors_id"]).any()),
        "binary_labels": bool(set(frame["responsive"].unique()) == {0, 1}),
    }
    audit["all_checks_pass"] = bool(
        audit["canonical_pairs_unique"]
        and audit["binary_labels"]
        and set(audit["valid_rows_by_species"]) == {"homo sapiens", "mus musculus"}
        and audit["valid_module_fraction"] > 0.85
    )
    (output_dir / "data_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not audit["all_checks_pass"]:
        raise SystemExit(f"Data audit failed: {audit}")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
