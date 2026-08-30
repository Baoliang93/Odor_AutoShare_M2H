#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from autoshare.biology import stable_hash
from autoshare.data import FeatureBank, make_module_loader, shuffle_labels_within_molecule
from autoshare.metrics import choose_threshold, classification_metrics, cluster_bootstrap_delta
from autoshare.model import MODULES, HumanAnchor, NaivePooled, ResidualTransferOR, binary_gates, policy_from_modules, random_matched_policy
from autoshare.splits import audit_split, make_split
from autoshare.training import counterfactual_search, positive_weight, predict, seed_everything, train_anchor, train_residual


CATALOG = {
    "human_only": ("anchor", "none"),
    "naive_pool": ("pooled", "real"),
    "fixed_tm67": ("residual_fixed", "real"),
    "autoshare_v2": ("residual_auto", "real"),
    "v2_no_mouse": ("residual_auto", "none"),
    "v2_within_shuffle": ("residual_auto", "within"),
    "v2_global_shuffle": ("residual_auto", "global"),
    "random_matched": ("residual_random", "real"),
    "fixed_tm5_real": ("residual_tm5", "real"),
    "fixed_tm5_no_mouse": ("residual_tm5", "none"),
    "fixed_tm5_within_shuffle": ("residual_tm5", "within"),
    "fixed_tm5_global_shuffle": ("residual_tm5", "global"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AutoShare-OR v2: counterfactual module transfer")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--models", nargs="*")
    parser.add_argument("--splits", nargs="*")
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--results-dir", default=None, help="Isolated output directory relative to project root")
    return parser.parse_args()


def device_from_arg(value: str) -> torch.device:
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device("cuda" if value == "auto" and torch.cuda.is_available() else ("cpu" if value == "auto" else value))


def make_anchor(model_config: dict[str, object], pooled: bool = False):
    cls = NaivePooled if pooled else HumanAnchor
    return cls(int(model_config["hidden_dim"]), int(model_config["mpnn_layers"]), float(model_config["dropout"]))


def embargo_auxiliary(auxiliary: pd.DataFrame, heldout: pd.DataFrame, split_name: str) -> tuple[pd.DataFrame, dict[str, int]]:
    result = auxiliary.copy()
    audit = {"before": int(len(result))}
    if split_name == "publication":
        forbidden = {x for raw in heldout.reference_groups for x in str(raw).split("|")}
        result = result[~result.reference_groups.map(lambda raw: bool(set(str(raw).split("|")) & forbidden))].copy()
        audit["publication_overlap"] = int(sum(bool(set(str(raw).split("|")) & forbidden) for raw in result.reference_groups))
    if split_name in {"scaffold_cold", "double_cold"}:
        forbidden = set(heldout.scaffold)
        result = result[~result.scaffold.isin(forbidden)].copy()
        audit["scaffold_overlap"] = int(len(set(result.scaffold) & forbidden))
    audit.update(after=int(len(result)), positives=int(result.responsive.sum()))
    return result.reset_index(drop=True), audit


def inner_partition(frame: pd.DataFrame, split_name: str, split_config: dict[str, object], search_config: dict[str, object], seed: int):
    config = dict(split_config)
    config.update({
        "train_fraction": float(search_config["meta_train_fraction"]),
        "validation_fraction": float(search_config["meta_validation_fraction"]),
        "test_fraction": float(search_config["meta_test_fraction"]),
        "search_trials": int(search_config["meta_search_trials"]),
        "minimum_test_positives": int(search_config["meta_minimum_positives"]),
    })
    assignment = make_split(frame, split_name, config, seed)
    check = audit_split(frame, assignment, split_name)
    if not check["all_invariants_pass"]:
        raise RuntimeError(f"Inner split audit failed: {check}")
    parts = tuple(frame[assignment.eq(name)].copy().reset_index(drop=True) for name in ("train", "validation", "test"))
    if any(int(x.responsive.sum()) == 0 for x in parts):
        raise RuntimeError("Inner train/validation/meta partition lacks positive rows")
    return (*parts, check)


def shuffled_source(frame: pd.DataFrame, mode: str, seed: int) -> tuple[pd.DataFrame | None, int]:
    if mode == "none":
        return None, 0
    if mode == "real":
        return frame.copy(), 0
    if mode == "within":
        result = shuffle_labels_within_molecule(frame, seed)
    elif mode == "global":
        result = frame.copy()
        rng = np.random.default_rng(seed)
        result["responsive"] = rng.permutation(result.responsive.to_numpy())
    else:
        raise ValueError(mode)
    return result, int((result.responsive.to_numpy() != frame.responsive.to_numpy()).sum())


def discover_policy(h_train, mouse, split_name, split_config, search_config, training_config, model_config, bank, batch_size, device, run_seed, output_dir):
    probabilities, checks = [], []
    folds = int(search_config["folds"])
    for fold in range(folds):
        fold_seed = run_seed + 10_007 * (fold + 1)
        inner_train, inner_val, inner_meta, check = inner_partition(h_train, split_name, split_config, search_config, fold_seed)
        search_mouse, embargo = embargo_auxiliary(mouse, pd.concat((inner_val, inner_meta), ignore_index=True), split_name)
        check["auxiliary_embargo"] = embargo
        checks.append(check)
        anchor_config = dict(training_config)
        anchor_config["epochs"] = int(search_config["anchor_epochs"])
        anchor_config["max_steps_per_epoch"] = search_config.get("max_steps_per_epoch")
        seed_everything(fold_seed)
        anchor = make_anchor(model_config)
        anchor, anchor_history = train_anchor(
            anchor,
            make_module_loader(inner_train, bank, batch_size, True, fold_seed),
            make_module_loader(inner_val, bank, batch_size, False, fold_seed),
            anchor_config, device, fold_seed,
            positive_weight(inner_train.responsive, training_config["positive_weight_cap"]),
        )
        seed_everything(fold_seed + 1)
        model = ResidualTransferOR(copy.deepcopy(anchor), int(model_config["adapter_rank"]), float(model_config["dropout"]))
        search_run_config = {**training_config, **search_config}
        probs, search_history = counterfactual_search(
            model,
            make_module_loader(inner_train, bank, batch_size, True, fold_seed),
            make_module_loader(search_mouse, bank, batch_size, True, fold_seed + 1),
            make_module_loader(inner_meta, bank, batch_size, False, fold_seed),
            search_run_config, device, fold_seed,
            positive_weight(inner_train.responsive, training_config["positive_weight_cap"]),
            positive_weight(search_mouse.responsive, training_config["positive_weight_cap"]),
        )
        probabilities.append(probs)
        pd.DataFrame(anchor_history).to_csv(output_dir / "search_histories" / f"{split_name}__fold{fold}__anchor.csv", index=False)
        pd.DataFrame(search_history).to_csv(output_dir / "search_histories" / f"{split_name}__fold{fold}__counterfactual.csv", index=False)
    matrix = np.stack(probabilities)
    votes = (matrix >= float(search_config["vote_threshold"])).sum(0)
    means = matrix.mean(0)
    selected = (votes >= int(search_config["consensus_votes"])) & (means >= float(search_config["consensus_probability"]))
    policy = {"modules": list(MODULES), "selected": selected.astype(int).tolist()}
    record = {
        "split_name": split_name, "fold_probabilities": matrix.tolist(), "mean_probabilities": means.tolist(),
        "votes": votes.tolist(), "policy": policy, "inner_split_audits": checks,
        "selection_rule": f"votes>={search_config['consensus_votes']} and mean_probability>={search_config['consensus_probability']}",
    }
    (output_dir / "policies" / f"{split_name}__autoshare_v2.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return policy, record


def main() -> None:
    args = parse_args()
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    models = args.models or (config["smoke"]["models"] if args.smoke else config["experiments"]["models"])
    splits = args.splits or (config["smoke"]["splits"] if args.smoke else config["splits"]["names"])
    seeds = args.seeds or (config["smoke"]["seeds"] if args.smoke else config["training"]["seeds"])
    unknown = set(models) - set(CATALOG)
    if unknown:
        raise SystemExit(f"Unknown models: {sorted(unknown)}")
    device = device_from_arg(args.device)
    training_config, search_config, split_config = map(dict, (config["training"], config["architecture_search"], config["splits"]))
    bootstrap_iterations = int(config["analysis"]["bootstrap_iterations"])
    if args.smoke:
        training_config["epochs"] = int(config["smoke"]["epochs"])
        training_config["max_steps_per_epoch"] = int(config["smoke"]["max_steps_per_epoch"])
        search_config.update({
            "anchor_epochs": int(config["smoke"]["anchor_epochs"]), "warmup_epochs": int(config["smoke"]["warmup_epochs"]),
            "search_epochs": int(config["smoke"]["search_epochs"]), "folds": int(config["smoke"]["search_folds"]),
            "max_steps_per_epoch": int(config["smoke"]["max_steps_per_epoch"]), "meta_search_trials": int(config["smoke"]["meta_search_trials"]),
        })
        split_config["search_trials"] = int(config["smoke"]["search_trials"])
        bootstrap_iterations = int(config["smoke"]["bootstrap_iterations"])

    frame = pd.read_csv(ROOT / config["data"]["processed_dir"] / "pairs_human_mouse.csv", low_memory=False)
    for column in ("id", "main_compounds_id", "main_receptors_id", "receptor_cluster"):
        frame[column] = frame[column].astype(str)
    frame["regions_valid"] = frame["regions_valid"].astype(str).str.lower().eq("true")
    if config["features"]["require_valid_modules"]:
        frame = frame[frame.regions_valid].reset_index(drop=True)
    human = frame[frame.receptor_species.eq(config["project"]["target_species"])].reset_index(drop=True)
    mouse_all = frame[frame.receptor_species.eq(config["project"]["auxiliary_species"])].reset_index(drop=True)
    bank = FeatureBank(frame, int(config["features"]["full_sequence_max_length"]), int(config["features"]["module_max_length"]))
    output_dir = Path(args.results_dir) if args.results_dir else Path(config["data"]["results_dir"])
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    for name in ("predictions", "histories", "search_histories", "policies", "splits", "checkpoints"):
        (output_dir / name).mkdir(parents=True, exist_ok=True)

    metric_rows, metadata_rows, bootstrap_rows = [], [], []
    audit = {"device": str(device), "smoke": args.smoke, "models": models, "splits": {}, "all_invariants_pass": True}
    base_seed, batch_size = int(config["project"]["seed"]), int(training_config["batch_size"])
    requires_auto = bool(set(models) & {"autoshare_v2", "v2_no_mouse", "v2_within_shuffle", "v2_global_shuffle", "random_matched"})

    for split_name in splits:
        assignment = make_split(human, split_name, split_config, base_seed)
        outer_check = audit_split(human, assignment, split_name)
        if not outer_check["all_invariants_pass"]:
            raise RuntimeError(f"Outer split audit failed: {outer_check}")
        h_train, h_val, h_test = (human[assignment.eq(x)].copy().reset_index(drop=True) for x in ("train", "validation", "test"))
        mouse, embargo = embargo_auxiliary(mouse_all, pd.concat((h_val, h_test), ignore_index=True), split_name)
        outer_check["auxiliary_embargo"] = embargo
        audit["splits"][split_name] = outer_check
        split_export = human[["id", "responsive", "main_compounds_id", "main_receptors_id", "scaffold", "receptor_cluster"]].copy()
        split_export["split"] = assignment
        split_export.to_csv(output_dir / "splits" / f"{split_name}.csv", index=False)

        for seed in seeds:
            run_seed = base_seed + int(seed) + stable_hash(split_name, 1_000_003)
            train_loader = make_module_loader(h_train, bank, batch_size, True, run_seed)
            val_loader = make_module_loader(h_val, bank, batch_size, False, run_seed)
            test_loader = make_module_loader(h_test, bank, batch_size, False, run_seed)
            seed_everything(run_seed)
            anchor, anchor_history = train_anchor(
                make_anchor(config["model"]), train_loader, val_loader, training_config, device, run_seed,
                positive_weight(h_train.responsive, training_config["positive_weight_cap"]),
            )
            anchor_state = copy.deepcopy(anchor.state_dict())
            pd.DataFrame(anchor_history).to_csv(output_dir / "histories" / f"{split_name}__human_only__seed{seed}.csv", index=False)
            torch.save(anchor_state, output_dir / "checkpoints" / f"{split_name}__human_anchor__seed{seed}.pt")

            auto_policy, policy_record = policy_from_modules(()), None
            if requires_auto:
                auto_policy, policy_record = discover_policy(
                    h_train, mouse, split_name, split_config, search_config, training_config, config["model"],
                    bank, batch_size, device, run_seed, output_dir,
                )
            policies = {
                "fixed_tm67": policy_from_modules(("tm6", "tm7")),
                "autoshare_v2": auto_policy, "v2_no_mouse": auto_policy,
                "v2_within_shuffle": auto_policy, "v2_global_shuffle": auto_policy,
                "random_matched": random_matched_policy(auto_policy, run_seed + 31),
                "fixed_tm5_real": policy_from_modules(("tm5",)),
                "fixed_tm5_no_mouse": policy_from_modules(("tm5",)),
                "fixed_tm5_within_shuffle": policy_from_modules(("tm5",)),
                "fixed_tm5_global_shuffle": policy_from_modules(("tm5",)),
            }
            predictions = {}
            for model_name in models:
                kind, source_mode = CATALOG[model_name]
                started = time.time()
                if kind == "anchor":
                    model, history, policy, source, changed = anchor, anchor_history, policy_from_modules(()), None, 0
                elif kind == "pooled":
                    source, changed = shuffled_source(mouse, source_mode, run_seed + 41)
                    pooled = pd.concat((h_train, source), ignore_index=True)
                    seed_everything(run_seed)
                    model, history = train_anchor(
                        make_anchor(config["model"], pooled=True), make_module_loader(pooled, bank, batch_size, True, run_seed),
                        val_loader, training_config, device, run_seed,
                        positive_weight(pooled.responsive, training_config["positive_weight_cap"]),
                    )
                    policy = {"fully_shared": True}
                else:
                    policy = policies[model_name]
                    source, changed = shuffled_source(mouse, source_mode, run_seed + 41)
                    seed_everything(run_seed + 73)
                    fresh_anchor = make_anchor(config["model"])
                    fresh_anchor.load_state_dict(anchor_state)
                    model = ResidualTransferOR(fresh_anchor, int(config["model"]["adapter_rank"]), float(config["model"]["dropout"]))
                    source_loader = make_module_loader(source, bank, batch_size, True, run_seed + 1) if source is not None else None
                    model, history = train_residual(
                        model, make_module_loader(h_train, bank, batch_size, True, run_seed), source_loader, val_loader,
                        binary_gates(policy, device), training_config, device, run_seed,
                        positive_weight(h_train.responsive, training_config["positive_weight_cap"]),
                        positive_weight(source.responsive if source is not None else mouse.responsive, training_config["positive_weight_cap"]),
                    )
                validation_probability, validation_labels, _ = predict(model, val_loader, device, gates=(binary_gates(policy, device) if kind.startswith("residual") else None))
                test_probability, test_labels, test_ids = predict(model, test_loader, device, gates=(binary_gates(policy, device) if kind.startswith("residual") else None))
                if test_ids != h_test.id.astype(str).tolist():
                    raise RuntimeError("Prediction row order changed")
                threshold = choose_threshold(validation_labels, validation_probability)
                scores = classification_metrics(test_labels, test_probability, threshold)
                scores.update(split_name=split_name, seed=int(seed), model=model_name)
                metric_rows.append(scores)
                predictions[model_name] = test_probability
                pd.DataFrame(history).to_csv(output_dir / "histories" / f"{split_name}__{model_name}__seed{seed}.csv", index=False)
                if kind.startswith("residual"):
                    (output_dir / "policies" / f"{split_name}__{model_name}__seed{seed}.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
                metadata_rows.append({
                    "split_name": split_name, "seed": int(seed), "model": model_name, "source_mode": source_mode,
                    "mouse_train_rows": int(0 if source is None else len(source)), "shuffle_changed_rows": int(changed),
                    "selected_count": int(sum(policy.get("selected", []))),
                    "selected_modules": "|".join(x for x, flag in zip(MODULES, policy.get("selected", [])) if flag),
                    "epochs_ran": int(len(history)), "seconds": time.time() - started,
                })

            export = h_test[["id", "responsive", "main_compounds_id", "main_receptors_id", "scaffold", "receptor_cluster"]].copy()
            for name, values in predictions.items():
                export[f"probability::{name}"] = values
            export.to_csv(output_dir / "predictions" / f"{split_name}__seed{seed}.csv", index=False)
            comparisons = []
            if "human_only" in predictions:
                comparisons += [(x, "human_only") for x in models if x != "human_only"]
            if "autoshare_v2" in predictions:
                comparisons += [("autoshare_v2", x) for x in ("naive_pool", "fixed_tm67", "v2_no_mouse", "v2_within_shuffle", "v2_global_shuffle", "random_matched") if x in predictions]
            if "fixed_tm5_real" in predictions:
                comparisons += [("fixed_tm5_real", x) for x in (
                    "human_only", "naive_pool", "fixed_tm5_no_mouse",
                    "fixed_tm5_within_shuffle", "fixed_tm5_global_shuffle",
                ) if x in predictions]
            for candidate, baseline in dict.fromkeys(comparisons):
                for unit in ("receptor_cluster", "scaffold"):
                    row = cluster_bootstrap_delta(
                        h_test.responsive.to_numpy(int), predictions[baseline], predictions[candidate], h_test[unit].astype(str).to_numpy(),
                        bootstrap_iterations, run_seed + stable_hash(f"{candidate}:{baseline}:{unit}", 1_000_003),
                    )
                    row.update(split_name=split_name, seed=int(seed), candidate=candidate, baseline=baseline, bootstrap_unit=unit)
                    bootstrap_rows.append(row)

    pd.DataFrame(metric_rows).to_csv(output_dir / "metrics.csv", index=False)
    pd.DataFrame(metadata_rows).to_csv(output_dir / "model_metadata.csv", index=False)
    pd.DataFrame(bootstrap_rows).to_csv(output_dir / "paired_bootstrap.csv", index=False)
    (output_dir / "run_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Finished {len(metric_rows)} runs on {device}; results: {output_dir}")


if __name__ == "__main__":
    main()
