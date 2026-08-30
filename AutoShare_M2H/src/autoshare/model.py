from __future__ import annotations

from typing import Dict, Iterable, List, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .biology import MODULE_NAMES

MODULES = tuple(name.lower() for name in MODULE_NAMES)


def policy_from_modules(names: Iterable[str]) -> Dict[str, object]:
    selected = {str(x).lower() for x in names}
    return {"modules": list(MODULES), "selected": [int(x in selected) for x in MODULES]}


def random_matched_policy(reference: Mapping[str, object], seed: int) -> Dict[str, object]:
    count = int(sum(int(x) for x in reference["selected"]))  # type: ignore[index]
    rng = np.random.default_rng(int(seed))
    indices = set(rng.choice(len(MODULES), size=count, replace=False).tolist()) if count else set()
    return {"modules": list(MODULES), "selected": [int(i in indices) for i in range(len(MODULES))]}


class MoleculeMPNN(nn.Module):
    def __init__(self, hidden_dim: int, layers: int, dropout: float):
        super().__init__()
        self.atom_embedding = nn.Embedding(119, hidden_dim, padding_idx=0)
        self.atom_aux = nn.Linear(6, hidden_dim)
        self.bond_embedding = nn.Embedding(5, hidden_dim)
        self.message_layers = nn.ModuleList([
            nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
            for _ in range(int(layers))
        ])
        self.update_layers = nn.ModuleList([nn.GRUCell(hidden_dim, hidden_dim) for _ in range(int(layers))])
        self.output = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())

    def forward(self, graph: Dict[str, torch.Tensor]) -> torch.Tensor:
        h = self.atom_embedding(graph["atom_type"]) + self.atom_aux(graph["atom_aux"])
        source, target = graph["edge_index"]
        for message_layer, update_layer in zip(self.message_layers, self.update_layers):
            aggregated = torch.zeros_like(h)
            if source.numel():
                edge = self.bond_embedding(graph["edge_type"])
                messages = message_layer(torch.cat((h[source], edge), dim=-1))
                aggregated.index_add_(0, target, messages)
            h = update_layer(aggregated, h)
        index = graph["graph_index"]
        n_graphs = int(graph["num_graphs"].item())
        sums = torch.zeros(n_graphs, h.shape[-1], device=h.device)
        sums.index_add_(0, index, h)
        means = sums / torch.bincount(index, minlength=n_graphs).clamp_min(1).unsqueeze(1)
        maxima = torch.stack([h[index.eq(i)].max(dim=0).values for i in range(n_graphs)])
        return self.output(torch.cat((means, maxima), dim=-1))


class ProteinCNN(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        embedding_dim = max(hidden_dim // 2, 16)
        widths = (3, 5, 7)
        channels = max(hidden_dim // len(widths), 8)
        self.embedding = nn.Embedding(21, embedding_dim, padding_idx=0)
        self.convolutions = nn.ModuleList([nn.Conv1d(embedding_dim, channels, w, padding=w // 2) for w in widths])
        self.output = nn.Sequential(
            nn.Linear(channels * len(widths) * 2, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout)
        )

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(tokens).transpose(1, 2)
        mask_f = mask.unsqueeze(1).float()
        pooled = []
        for convolution in self.convolutions:
            values = F.silu(convolution(embedded)) * mask_f
            pooled.append(values.sum(-1) / mask_f.sum(-1).clamp_min(1.0))
            maximum = values.masked_fill(~mask.unsqueeze(1), -1e9).max(-1).values
            pooled.append(torch.where(mask.any(1, keepdim=True), maximum, torch.zeros_like(maximum)))
        return self.output(torch.cat(pooled, -1)) * mask.any(1, keepdim=True)


class Interaction(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2), nn.LayerNorm(hidden_dim * 2), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim * 2, hidden_dim), nn.SiLU(),
        )

    def forward(self, molecule: torch.Tensor, receptor: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat((molecule, receptor, molecule * receptor, torch.abs(molecule - receptor)), -1))


class LowRankModuleAdapter(nn.Module):
    def __init__(self, hidden_dim: int, rank: int, dropout: float):
        super().__init__()
        self.down = nn.Linear(hidden_dim * 4, rank)
        self.up = nn.Linear(rank, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, molecule: torch.Tensor, receptor: torch.Tensor) -> torch.Tensor:
        x = torch.cat((molecule, receptor, molecule * receptor, torch.abs(molecule - receptor)), -1)
        return self.up(self.dropout(F.silu(self.down(x))))


def _stack_modules(batch: Dict[str, object]) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = torch.stack([batch["module_tokens"][name] for name in MODULES], dim=1)  # type: ignore[index]
    masks = torch.stack([batch["module_masks"][name] for name in MODULES], dim=1)  # type: ignore[index]
    return tokens, masks


class HumanAnchor(nn.Module):
    """Human-only model and the exact g=0 anchor of transfer models."""

    def __init__(self, hidden_dim: int = 128, mpnn_layers: int = 3, dropout: float = 0.15):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.molecule_encoder = MoleculeMPNN(hidden_dim, mpnn_layers, dropout)
        self.receptor_encoder = ProteinCNN(hidden_dim, dropout)
        self.module_embedding = nn.Embedding(len(MODULES), hidden_dim)
        self.interaction = Interaction(hidden_dim, dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def representation(self, batch: Dict[str, object]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        molecule = self.molecule_encoder(batch["graph"])  # type: ignore[arg-type]
        tokens, masks = _stack_modules(batch)
        batch_size, module_count, length = tokens.shape
        flat_mask = masks.reshape(batch_size * module_count, length)
        receptor = self.receptor_encoder(tokens.reshape(batch_size * module_count, length), flat_mask)
        module_ids = torch.arange(module_count, device=tokens.device).repeat(batch_size)
        receptor = (receptor + self.module_embedding(module_ids)).reshape(batch_size, module_count, -1)
        valid = masks.any(-1).unsqueeze(-1).float()
        receptor = receptor * valid
        expanded = molecule[:, None, :].expand(-1, module_count, -1)
        values = self.interaction(expanded.reshape(batch_size * module_count, -1), receptor.reshape(batch_size * module_count, -1))
        values = values.reshape(batch_size, module_count, -1) * valid
        return values.sum(1) / valid.sum(1).clamp_min(1.0), molecule, receptor

    def forward(self, batch: Dict[str, object], species: str = "human") -> Dict[str, torch.Tensor]:
        representation, _, _ = self.representation(batch)
        return {"logit": self.head(representation).squeeze(-1), "representation": representation}


class NaivePooled(HumanAnchor):
    """One fully shared network trained on the union of human and mouse rows."""


class ResidualTransferOR(nn.Module):
    """Frozen human anchor plus globally gated module-specific residuals."""

    def __init__(self, anchor: HumanAnchor, rank: int = 16, dropout: float = 0.15):
        super().__init__()
        self.anchor = anchor
        hidden_dim = anchor.hidden_dim
        self.mouse_receptor_encoder = ProteinCNN(hidden_dim, dropout)
        self.mouse_module_embedding = nn.Embedding(len(MODULES), hidden_dim)
        self.mouse_interaction = Interaction(hidden_dim, dropout)
        self.mouse_head = nn.Linear(hidden_dim, 1)
        self.shared_receptor_encoder = ProteinCNN(hidden_dim, dropout)
        self.shared_module_embedding = nn.Embedding(len(MODULES), hidden_dim)
        self.adapters = nn.ModuleList([LowRankModuleAdapter(hidden_dim, rank, dropout) for _ in MODULES])
        self.gate_logits = nn.Parameter(torch.zeros(len(MODULES)))
        self.initialize_from_anchor()
        self.freeze_anchor()

    def initialize_from_anchor(self) -> None:
        self.shared_receptor_encoder.load_state_dict(self.anchor.receptor_encoder.state_dict())
        self.shared_module_embedding.load_state_dict(self.anchor.module_embedding.state_dict())
        self.mouse_receptor_encoder.load_state_dict(self.anchor.receptor_encoder.state_dict())
        self.mouse_module_embedding.load_state_dict(self.anchor.module_embedding.state_dict())
        self.mouse_interaction.load_state_dict(self.anchor.interaction.state_dict())
        self.mouse_head.load_state_dict(self.anchor.head.state_dict())

    def freeze_anchor(self) -> None:
        for parameter in self.anchor.parameters():
            parameter.requires_grad_(False)
        self.anchor.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.anchor.eval()
        return self

    def gate_probabilities(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_logits)

    def shared_named_parameters(self) -> List[tuple[str, nn.Parameter]]:
        # The unrolled step is deliberately restricted to the 15 module adapters.
        # This keeps the counterfactual local, interpretable, and computationally tractable.
        return [(name, value) for name, value in self.named_parameters() if name.startswith("adapters.")]

    def weight_parameters(self) -> List[nn.Parameter]:
        return [p for name, p in self.named_parameters() if name != "gate_logits" and p.requires_grad]

    def forward(self, batch: Dict[str, object], species: str = "human", gates: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        gates = self.gate_probabilities() if gates is None else gates
        tokens, masks = _stack_modules(batch)
        batch_size, module_count, length = tokens.shape
        flat_tokens = tokens.reshape(batch_size * module_count, length)
        flat_masks = masks.reshape(batch_size * module_count, length)
        module_ids = torch.arange(module_count, device=tokens.device).repeat(batch_size)
        valid = masks.any(-1).unsqueeze(-1).float()
        with torch.no_grad():
            molecule = self.anchor.molecule_encoder(batch["graph"])  # type: ignore[arg-type]
        shared_receptor = self.shared_receptor_encoder(flat_tokens, flat_masks) + self.shared_module_embedding(module_ids)
        shared_receptor = shared_receptor.reshape(batch_size, module_count, -1) * valid
        expanded = molecule[:, None, :].expand(-1, module_count, -1)
        residuals = torch.stack([self.adapters[k](expanded[:, k], shared_receptor[:, k]) for k in range(module_count)], 1) * valid

        if species == "human":
            with torch.no_grad():
                base, _, _ = self.anchor.representation(batch)
            representation = base + (residuals * gates.view(1, -1, 1)).sum(1) / valid.sum(1).clamp_min(1.0)
            logit = self.anchor.head(representation).squeeze(-1)
        elif species == "mouse":
            receptor = self.mouse_receptor_encoder(flat_tokens, flat_masks) + self.mouse_module_embedding(module_ids)
            receptor = receptor.reshape(batch_size, module_count, -1) * valid
            base = self.mouse_interaction(expanded.reshape(batch_size * module_count, -1), receptor.reshape(batch_size * module_count, -1))
            base = base.reshape(batch_size, module_count, -1) * valid
            representation = (base + residuals * gates.view(1, -1, 1)).sum(1) / valid.sum(1).clamp_min(1.0)
            logit = self.mouse_head(representation).squeeze(-1)
        else:
            raise ValueError(f"Unknown species: {species}")
        return {"logit": logit, "representation": representation}


def binary_gates(policy: Mapping[str, object], device: torch.device) -> torch.Tensor:
    return torch.tensor(policy["selected"], dtype=torch.float32, device=device)  # type: ignore[arg-type]
