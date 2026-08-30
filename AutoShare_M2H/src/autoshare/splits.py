from __future__ import annotations

from typing import Dict, Mapping, Sequence

import numpy as np
import pandas as pd


PARTITIONS = ("train", "validation", "test")


def _partition_score(frame: pd.DataFrame, assignment: pd.Series, ratios: np.ndarray) -> float:
    kept = assignment.isin(PARTITIONS)
    subset = frame.loc[kept].copy()
    subset["_split"] = assignment.loc[kept]
    counts = subset.groupby("_split").size().reindex(PARTITIONS, fill_value=0).to_numpy(float)
    positives = subset.groupby("_split")["responsive"].sum().reindex(PARTITIONS, fill_value=0).to_numpy(float)
    if np.any(counts == 0) or np.any(positives == 0):
        return float("inf")
    size_error = np.square(counts / counts.sum() - ratios).sum()
    rates = positives / counts
    prevalence_error = np.square(rates - subset["responsive"].mean()).sum()
    return float(size_error + 0.35 * prevalence_error + 2.0 * (1.0 - kept.mean()))


def group_partition(
    frame: pd.DataFrame,
    group_col: str,
    ratios: Sequence[float],
    seed: int,
    trials: int,
    minimum_positives: int,
) -> pd.Series:
    ratios_array = np.asarray(ratios, dtype=float)
    ratios_array /= ratios_array.sum()
    groups = frame[group_col].astype(str)
    unique_groups = groups.drop_duplicates().to_numpy()
    best_score, best = float("inf"), None
    for trial in range(int(trials)):
        rng = np.random.default_rng(int(seed) + trial * 104729)
        labels = rng.choice(PARTITIONS, len(unique_groups), p=ratios_array)
        assignment = groups.map(dict(zip(unique_groups, labels)))
        if any(frame.loc[assignment.eq(name), "responsive"].sum() < minimum_positives for name in ("validation", "test")):
            continue
        score = _partition_score(frame, assignment, ratios_array)
        if score < best_score:
            best_score, best = score, assignment.copy()
    if best is None:
        raise RuntimeError(f"Could not construct split for {group_col}")
    return best


def publication_partition(frame: pd.DataFrame, ratios: Sequence[float], seed: int, trials: int, minimum_positives: int) -> pd.Series:
    # Pairs supported by publications assigned to different partitions are dropped.
    ref_sets = frame["reference_groups"].map(lambda x: tuple(sorted(set(str(x).split("|")))))
    refs = sorted({ref for values in ref_sets for ref in values})
    largest = max(refs, key=lambda ref: sum(ref in values for values in ref_sets))
    remaining = [ref for ref in refs if ref != largest]
    ratios_array = np.asarray(ratios, dtype=float)
    ratios_array /= ratios_array.sum()
    best_score, best = float("inf"), None
    for trial in range(int(trials)):
        rng = np.random.default_rng(int(seed) + trial * 130363)
        mapping = {largest: "train"}
        mapping.update(dict(zip(remaining, rng.choice(PARTITIONS, len(remaining), p=ratios_array))))
        assignment = pd.Series([
            next(iter(parts)) if len(parts := {mapping[x] for x in values}) == 1 else "dropped"
            for values in ref_sets
        ], index=frame.index, dtype=str)
        if any(frame.loc[assignment.eq(name), "responsive"].sum() < minimum_positives for name in ("validation", "test")):
            continue
        score = _partition_score(frame, assignment, ratios_array)
        if score < best_score:
            best_score, best = score, assignment.copy()
    if best is None:
        raise RuntimeError("Could not construct publication split")
    return best


def make_split(frame: pd.DataFrame, name: str, config: Mapping[str, object], seed: int) -> pd.Series:
    common = dict(
        ratios=(config["train_fraction"], config["validation_fraction"], config["test_fraction"]),
        seed=seed,
        trials=int(config["search_trials"]),
        minimum_positives=int(config["minimum_test_positives"]),
    )
    if name == "publication":
        return publication_partition(frame, **common)
    if name == "receptor_cold":
        return group_partition(frame, "receptor_cluster", **common)
    if name == "scaffold_cold":
        return group_partition(frame, "scaffold", **common)
    if name == "double_cold":
        receptor = group_partition(frame, "receptor_cluster", **common)
        scaffold = group_partition(frame, "scaffold", **{**common, "seed": seed + 7919})
        return pd.Series(np.where(receptor.eq(scaffold), receptor, "dropped"), index=frame.index)
    raise ValueError(f"Unknown split {name}")


def audit_split(frame: pd.DataFrame, assignment: pd.Series, name: str) -> Dict[str, object]:
    assigned = frame.copy()
    assigned["split"] = assignment
    kept = assigned[assigned["split"].isin(PARTITIONS)]

    def disjoint(column: str) -> bool:
        values = {part: set(kept.loc[kept.split.eq(part), column].astype(str)) for part in PARTITIONS}
        return all(not (values[a] & values[b]) for i, a in enumerate(PARTITIONS) for b in PARTITIONS[i + 1 :])

    checks: Dict[str, object] = {
        "rows_by_split": kept.groupby("split").size().astype(int).to_dict(),
        "positives_by_split": kept.groupby("split")["responsive"].sum().astype(int).to_dict(),
        "dropped_rows": int(len(frame) - len(kept)),
        "pair_ids_disjoint": disjoint("id"),
    }
    if name in {"receptor_cold", "double_cold"}:
        checks["receptor_clusters_disjoint"] = disjoint("receptor_cluster")
    if name in {"scaffold_cold", "double_cold"}:
        checks["scaffolds_disjoint"] = disjoint("scaffold")
    if name == "publication":
        ref_sets = {}
        for part in PARTITIONS:
            ref_sets[part] = {x for raw in kept.loc[kept.split.eq(part), "reference_groups"] for x in str(raw).split("|")}
        checks["publications_disjoint"] = all(not (ref_sets[a] & ref_sets[b]) for i, a in enumerate(PARTITIONS) for b in PARTITIONS[i + 1 :])
    checks["all_invariants_pass"] = bool(all(v for v in checks.values() if isinstance(v, (bool, np.bool_))))
    return checks
