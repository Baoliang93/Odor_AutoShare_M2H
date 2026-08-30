from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics.pairwise import cosine_distances
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .biology import MODULE_NAMES, clean_sequence, deterministic_matched_region, extract_regions, tokenize


RDLogger.DisableLog("rdApp.*")

REQUIRED = {
    "pairs.csv": {"id", "responsive", "data_quality", "main_compounds_id", "main_receptors_id"},
    "experiments.csv": {"pairs_id", "references_id"},
    "main_compounds.csv": {"id", "smiles", "mixture"},
    "main_receptors.csv": {"id", "sequence", "mutated_sequence", "mutation", "blast_id"},
    "blast.csv": {"id", "species", "blast_gene_name", "blast_bw"},
    "references.csv": {"id", "reference", "doi"},
}


def shuffle_labels_within_molecule(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Permute labels within odorant while preserving every odorant's label count."""
    result = frame.copy()
    rng = np.random.default_rng(seed)
    label_column = result.columns.get_loc("responsive")
    for indices in result.groupby("main_compounds_id", sort=True).indices.values():
        positions = np.asarray(indices, dtype=int)
        result.iloc[positions, label_column] = rng.permutation(
            result.iloc[positions]["responsive"].to_numpy()
        )
    return result


def _read(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=";", dtype=str, keep_default_na=False, low_memory=False)
    missing = REQUIRED[path.name] - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name} missing columns {sorted(missing)}")
    return frame


def _reference_key(doi: str, reference: str) -> str:
    doi = str(doi).strip().lower().replace("https://doi.org/", "").rstrip("/")
    return doi or "reftext:" + hashlib.sha1(str(reference).strip().lower().encode()).hexdigest()


def _scaffold(smiles: str, compound_id: str) -> Tuple[str, str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "", ""
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    core = MurckoScaffold.GetScaffoldForMol(mol)
    scaffold = Chem.MolToSmiles(core, canonical=True, isomericSmiles=False)
    return canonical, scaffold or f"ACYCLIC::{compound_id}"


def prepare_m2or(raw_dir: Path, receptor_cluster_similarity: float = 0.70) -> pd.DataFrame:
    tables = {name: _read(raw_dir / name) for name in REQUIRED}
    compounds = tables["main_compounds.csv"].rename(columns={"id": "compound_id", "smiles": "canonical_source_smiles"})
    receptors = tables["main_receptors.csv"].rename(columns={
        "id": "receptor_id", "sequence": "wildtype_sequence", "mutated_sequence": "construct_sequence",
        "mutation": "mutation_text", "blast_id": "blast_id_join",
    })
    blast = tables["blast.csv"].rename(columns={
        "id": "blast_id_value", "species": "receptor_species", "blast_gene_name": "gene_name", "blast_bw": "blast_bw_json",
    })
    frame = tables["pairs.csv"].merge(
        compounds[["compound_id", "canonical_source_smiles", "mixture"]],
        left_on="main_compounds_id", right_on="compound_id", validate="many_to_one",
    ).merge(
        receptors[["receptor_id", "wildtype_sequence", "construct_sequence", "mutation_text", "blast_id_join"]],
        left_on="main_receptors_id", right_on="receptor_id", validate="many_to_one",
    ).merge(
        blast[["blast_id_value", "receptor_species", "gene_name", "blast_bw_json"]],
        left_on="blast_id_join", right_on="blast_id_value", validate="many_to_one",
    )
    frame = frame[frame["mixture"].str.strip().str.lower().ne("mixture")].copy()
    frame["responsive"] = pd.to_numeric(frame["responsive"], errors="raise").astype("int8")
    frame["receptor_species"] = frame["receptor_species"].str.strip().str.lower()
    frame = frame[frame["receptor_species"].isin({"homo sapiens", "mus musculus"})].copy()
    frame["construct_sequence"] = frame["construct_sequence"].map(clean_sequence)
    frame["wildtype_sequence"] = frame["wildtype_sequence"].map(clean_sequence)
    frame["is_mutant"] = frame["mutation_text"].str.strip().ne("")

    mol_values = {}
    for row in frame[["main_compounds_id", "canonical_source_smiles"]].drop_duplicates().itertuples(index=False):
        mol_values[str(row.main_compounds_id)] = _scaffold(row.canonical_source_smiles, str(row.main_compounds_id))
    frame["smiles"] = frame["main_compounds_id"].astype(str).map(lambda x: mol_values[x][0])
    frame["scaffold"] = frame["main_compounds_id"].astype(str).map(lambda x: mol_values[x][1])
    frame = frame[frame["smiles"].ne("")].copy()

    unique_receptors = frame[["main_receptors_id", "construct_sequence", "blast_bw_json"]].drop_duplicates("main_receptors_id")
    region_map: Dict[str, Dict[str, str]] = {}
    validity = {}
    notes = {}
    for row in unique_receptors.itertuples(index=False):
        regions, valid, note = extract_regions(row.construct_sequence, row.blast_bw_json)
        receptor_id = str(row.main_receptors_id)
        region_map[receptor_id], validity[receptor_id], notes[receptor_id] = regions, valid, note
    for region in (*MODULE_NAMES, "POCKET", "TM67"):
        frame[f"seq_{region.lower()}"] = frame["main_receptors_id"].astype(str).map(
            lambda receptor_id, key=region: region_map.get(receptor_id, {}).get(key, "")
        )
    frame["regions_valid"] = frame["main_receptors_id"].astype(str).map(validity).fillna(False)
    frame["region_note"] = frame["main_receptors_id"].astype(str).map(notes)
    # The length-matched control is sampled only from TM1/TM2/TM4, so it can
    # never accidentally include the proposed TM6/TM7 mechanism.
    random_map = {}
    for receptor_id, regions in region_map.items():
        target_length = len(regions.get("TM6", "")) + len(regions.get("TM7", ""))
        outside = "X".join(regions.get(name, "") for name in ("TM1", "TM2", "TM4"))
        random_map[receptor_id] = deterministic_matched_region(outside, target_length, receptor_id)
    frame["seq_random"] = frame["main_receptors_id"].astype(str).map(random_map).fillna("")

    refs = tables["references.csv"].copy()
    refs["reference_group"] = [_reference_key(d, r) for d, r in zip(refs["doi"], refs["reference"])]
    ref_map = dict(zip(refs["id"], refs["reference_group"]))
    experiments = tables["experiments.csv"]
    linked = experiments[experiments["pairs_id"].str.strip().ne("")].copy()
    linked["reference_group"] = linked["references_id"].map(ref_map)
    pair_refs = linked.groupby("pairs_id")["reference_group"].agg(lambda x: "|".join(sorted(set(x))))
    frame["reference_groups"] = frame["id"].map(pair_refs).fillna("")
    if frame["reference_groups"].eq("").any():
        raise ValueError("Retained pairs without publication references")

    wildtypes = frame[["wildtype_sequence"]].drop_duplicates().reset_index(drop=True)
    vectorizer = HashingVectorizer(analyzer="char", ngram_range=(3, 3), n_features=2048, alternate_sign=False, norm="l2", lowercase=False)
    matrix = vectorizer.transform(wildtypes["wildtype_sequence"])
    distances = cosine_distances(matrix)
    np.fill_diagonal(distances, 0.0)
    kwargs = dict(n_clusters=None, linkage="average", distance_threshold=1.0 - float(receptor_cluster_similarity))
    try:
        labels = AgglomerativeClustering(metric="precomputed", **kwargs).fit_predict(distances)
    except TypeError:
        labels = AgglomerativeClustering(affinity="precomputed", **kwargs).fit_predict(distances)
    frame["receptor_cluster"] = frame["wildtype_sequence"].map(dict(zip(wildtypes["wildtype_sequence"], labels.astype(str))))

    if frame.duplicated(["main_compounds_id", "main_receptors_id"]).any():
        raise ValueError("Canonical receptor-compound pairs are not unique")
    return frame.reset_index(drop=True)


@dataclass
class MoleculeGraph:
    atom_type: np.ndarray
    atom_aux: np.ndarray
    edge_index: np.ndarray
    edge_type: np.ndarray


def molecule_graph(smiles: str) -> MoleculeGraph:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError(f"Invalid SMILES {smiles!r}")
    atom_type, atom_aux = [], []
    hybrid_map = {
        Chem.rdchem.HybridizationType.SP: 0,
        Chem.rdchem.HybridizationType.SP2: 1,
        Chem.rdchem.HybridizationType.SP3: 2,
    }
    for atom in mol.GetAtoms():
        atom_type.append(min(int(atom.GetAtomicNum()), 118))
        atom_aux.append([
            atom.GetTotalDegree() / 6.0,
            atom.GetFormalCharge() / 4.0,
            atom.GetTotalNumHs() / 4.0,
            float(atom.GetIsAromatic()),
            float(atom.IsInRing()),
            hybrid_map.get(atom.GetHybridization(), 3) / 3.0,
        ])
    sources, targets, edge_type = [], [], []
    bond_map = {
        Chem.rdchem.BondType.SINGLE: 0,
        Chem.rdchem.BondType.DOUBLE: 1,
        Chem.rdchem.BondType.TRIPLE: 2,
        Chem.rdchem.BondType.AROMATIC: 3,
    }
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        kind = bond_map.get(bond.GetBondType(), 4)
        sources.extend((i, j)); targets.extend((j, i)); edge_type.extend((kind, kind))
    return MoleculeGraph(
        np.asarray(atom_type, dtype=np.int64), np.asarray(atom_aux, dtype=np.float32),
        np.asarray([sources, targets], dtype=np.int64), np.asarray(edge_type, dtype=np.int64),
    )


class FeatureBank:
    def __init__(self, frame: pd.DataFrame, full_length: int, region_length: int):
        self.full_length, self.region_length = int(full_length), int(region_length)
        self.graphs = {str(row.main_compounds_id): molecule_graph(row.smiles) for row in frame[["main_compounds_id", "smiles"]].drop_duplicates().itertuples(index=False)}
        receptor_rows = frame.drop_duplicates("main_receptors_id")
        self.full = {}
        self.modules: Dict[str, Dict[str, Tuple[list[int], list[int]]]] = {}
        self.regions: Dict[str, Dict[str, Tuple[list[int], list[int]]]] = {}
        for row in receptor_rows.itertuples(index=False):
            receptor_id = str(row.main_receptors_id)
            self.full[receptor_id] = tokenize(row.construct_sequence, self.full_length)
            self.modules[receptor_id] = {
                name.lower(): tokenize(getattr(row, f"seq_{name.lower()}"), self.region_length)
                for name in MODULE_NAMES
            }
            self.regions[receptor_id] = {}
            for name in ("tm6", "tm7", "tm67", "pocket", "tm3", "tm5", "ecl2", "random", "full"):
                sequence = row.construct_sequence if name == "full" else getattr(row, f"seq_{name}")
                self.regions[receptor_id][name] = tokenize(sequence, self.region_length)


class PairDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> int:
        return int(index)


def _batch_graphs(graphs: Sequence[MoleculeGraph]) -> Dict[str, torch.Tensor]:
    atom_type, atom_aux, edge_indices, edge_types, graph_index = [], [], [], [], []
    offset = 0
    for graph_id, graph in enumerate(graphs):
        atom_type.append(graph.atom_type); atom_aux.append(graph.atom_aux)
        graph_index.append(np.full(len(graph.atom_type), graph_id, dtype=np.int64))
        if graph.edge_index.shape[1]:
            edge_indices.append(graph.edge_index + offset); edge_types.append(graph.edge_type)
        offset += len(graph.atom_type)
    edge_index = np.concatenate(edge_indices, axis=1) if edge_indices else np.empty((2, 0), dtype=np.int64)
    edge_type = np.concatenate(edge_types) if edge_types else np.empty(0, dtype=np.int64)
    return {
        "atom_type": torch.as_tensor(np.concatenate(atom_type), dtype=torch.long),
        "atom_aux": torch.as_tensor(np.concatenate(atom_aux), dtype=torch.float32),
        "edge_index": torch.as_tensor(edge_index, dtype=torch.long),
        "edge_type": torch.as_tensor(edge_type, dtype=torch.long),
        "graph_index": torch.as_tensor(np.concatenate(graph_index), dtype=torch.long),
        "num_graphs": torch.tensor(len(graphs), dtype=torch.long),
    }


def collate_pairs(indices: Sequence[int], dataset: PairDataset, bank: FeatureBank, region: str) -> Dict[str, object]:
    rows = dataset.frame.iloc[list(indices)]
    molecule_ids = rows["main_compounds_id"].astype(str).tolist()
    receptor_ids = rows["main_receptors_id"].astype(str).tolist()
    full = [bank.full[x] for x in receptor_ids]
    conserved = [bank.regions[x][region] for x in receptor_ids]
    tm6 = [bank.regions[x]["tm6"] for x in receptor_ids]
    tm7 = [bank.regions[x]["tm7"] for x in receptor_ids]
    return {
        "graph": _batch_graphs([bank.graphs[x] for x in molecule_ids]),
        "full_tokens": torch.tensor([x[0] for x in full], dtype=torch.long),
        "full_mask": torch.tensor([x[1] for x in full], dtype=torch.bool),
        "region_tokens": torch.tensor([x[0] for x in conserved], dtype=torch.long),
        "region_mask": torch.tensor([x[1] for x in conserved], dtype=torch.bool),
        "tm6_tokens": torch.tensor([x[0] for x in tm6], dtype=torch.long),
        "tm6_mask": torch.tensor([x[1] for x in tm6], dtype=torch.bool),
        "tm7_tokens": torch.tensor([x[0] for x in tm7], dtype=torch.long),
        "tm7_mask": torch.tensor([x[1] for x in tm7], dtype=torch.bool),
        "label": torch.tensor(rows["responsive"].to_numpy(float), dtype=torch.float32),
        "row_id": rows["id"].astype(str).tolist(),
        "molecule_id": molecule_ids,
        "receptor_id": receptor_ids,
    }


def make_loader(frame: pd.DataFrame, bank: FeatureBank, region: str, batch_size: int, shuffle: bool, seed: int, balance: bool = False) -> DataLoader:
    dataset = PairDataset(frame)
    generator = torch.Generator().manual_seed(int(seed))
    sampler = None
    if balance:
        labels = dataset.frame["responsive"].to_numpy(int)
        counts = np.bincount(labels, minlength=2).astype(float)
        weights = np.asarray([1.0 / max(counts[y], 1.0) for y in labels])
        sampler = WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(labels), replacement=True, generator=generator)
        shuffle = False
    return DataLoader(
        dataset, batch_size=int(batch_size), shuffle=shuffle, sampler=sampler, generator=generator,
        num_workers=0, collate_fn=partial(collate_pairs, dataset=dataset, bank=bank, region=region), drop_last=False,
    )


def collate_module_pairs(indices: Sequence[int], dataset: PairDataset, bank: FeatureBank) -> Dict[str, object]:
    rows = dataset.frame.iloc[list(indices)]
    molecule_ids = rows["main_compounds_id"].astype(str).tolist()
    receptor_ids = rows["main_receptors_id"].astype(str).tolist()
    module_tokens, module_masks = {}, {}
    for module_name in (name.lower() for name in MODULE_NAMES):
        values = [bank.modules[receptor_id][module_name] for receptor_id in receptor_ids]
        module_tokens[module_name] = torch.tensor([value[0] for value in values], dtype=torch.long)
        module_masks[module_name] = torch.tensor([value[1] for value in values], dtype=torch.bool)
    return {
        "graph": _batch_graphs([bank.graphs[x] for x in molecule_ids]),
        "module_tokens": module_tokens,
        "module_masks": module_masks,
        "label": torch.tensor(rows["responsive"].to_numpy(float), dtype=torch.float32),
        "row_id": rows["id"].astype(str).tolist(),
        "molecule_id": molecule_ids,
        "receptor_id": receptor_ids,
    }


def make_module_loader(
    frame: pd.DataFrame,
    bank: FeatureBank,
    batch_size: int,
    shuffle: bool,
    seed: int,
    balance: bool = False,
) -> DataLoader:
    dataset = PairDataset(frame)
    generator = torch.Generator().manual_seed(int(seed))
    sampler = None
    if balance:
        labels = dataset.frame["responsive"].to_numpy(int)
        counts = np.bincount(labels, minlength=2).astype(float)
        weights = np.asarray([1.0 / max(counts[y], 1.0) for y in labels])
        sampler = WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double), len(labels), replacement=True, generator=generator
        )
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=shuffle,
        sampler=sampler,
        generator=generator,
        num_workers=0,
        collate_fn=partial(collate_module_pairs, dataset=dataset, bank=bank),
        drop_last=False,
    )


class TripletDataset(Dataset):
    def __init__(self, anchors: pd.DataFrame, positives: pd.DataFrame, negatives: pd.DataFrame):
        self.parts = [x.reset_index(drop=True) for x in (anchors, positives, negatives)]

    def __len__(self) -> int:
        return len(self.parts[0])

    def __getitem__(self, index: int) -> int:
        return int(index)


def build_active_triplets(human: pd.DataFrame, mouse: pd.DataFrame, per_molecule: int, seed: int) -> TripletDataset | None:
    rng, triples = np.random.default_rng(seed), []
    shared = sorted(set(human["main_compounds_id"].astype(str)) & set(mouse["main_compounds_id"].astype(str)))
    for molecule in shared:
        h = human[human["main_compounds_id"].astype(str).eq(molecule)]
        m = mouse[mouse["main_compounds_id"].astype(str).eq(molecule)]
        h1, h0 = h[h.responsive.eq(1)], h[h.responsive.eq(0)]
        m1, m0 = m[m.responsive.eq(1)], m[m.responsive.eq(0)]
        candidates = []
        # Direction is deliberately fixed to mouse -> human: the human active
        # receptor is the anchor and mouse labels organize its conserved space.
        if len(h1) and len(m1) and len(m0):
            candidates.append((h1, m1, m0))
        for anchor_pool, positive_pool, negative_pool in candidates:
            for _ in range(int(per_molecule)):
                triples.append((
                    anchor_pool.iloc[int(rng.integers(len(anchor_pool)))],
                    positive_pool.iloc[int(rng.integers(len(positive_pool)))],
                    negative_pool.iloc[int(rng.integers(len(negative_pool)))],
                ))
    if not triples:
        return None
    return TripletDataset(
        pd.DataFrame([x[0] for x in triples]), pd.DataFrame([x[1] for x in triples]), pd.DataFrame([x[2] for x in triples])
    )


def collate_triplets(indices: Sequence[int], dataset: TripletDataset, bank: FeatureBank, region: str) -> Tuple[Dict[str, object], Dict[str, object], Dict[str, object]]:
    batches = []
    for frame in dataset.parts:
        pair_dataset = PairDataset(frame.iloc[list(indices)].reset_index(drop=True))
        batches.append(collate_pairs(range(len(pair_dataset)), pair_dataset, bank, region))
    return tuple(batches)  # type: ignore[return-value]


def make_triplet_loader(dataset: TripletDataset | None, bank: FeatureBank, region: str, batch_size: int, seed: int) -> DataLoader | None:
    if dataset is None:
        return None
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0,
                      collate_fn=partial(collate_triplets, dataset=dataset, bank=bank, region=region))


def move_batch(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    output = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            output[key] = value.to(device)
        elif isinstance(value, dict):
            output[key] = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in value.items()}
        else:
            output[key] = value
    return output
