from __future__ import annotations

import copy
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.func import functional_call

from .data import move_batch
from .model import HumanAnchor, ResidualTransferOR


def seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(True, warn_only=True)


def positive_weight(labels, cap: float = 20.0) -> float:
    labels = np.asarray(labels, dtype=int)
    positives = max(int(labels.sum()), 1)
    negatives = max(int(len(labels) - positives), 1)
    return float(min(negatives / positives, float(cap)))


def classification_loss(logit: torch.Tensor, label: torch.Tensor, weight: float) -> torch.Tensor:
    return nn.functional.binary_cross_entropy_with_logits(
        logit, label, pos_weight=torch.tensor(float(weight), device=logit.device)
    )


def _next(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


@torch.no_grad()
def predict(model, loader, device: torch.device, species: str = "human", gates: torch.Tensor | None = None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    model.eval()
    probabilities, labels, row_ids = [], [], []
    for batch in loader:
        batch = move_batch(batch, device)
        output = model(batch, species, gates) if isinstance(model, ResidualTransferOR) else model(batch, species)
        probabilities.append(torch.sigmoid(output["logit"]).cpu().numpy())
        labels.append(batch["label"].cpu().numpy())  # type: ignore[union-attr]
        row_ids.extend(batch["row_id"])  # type: ignore[arg-type]
    return np.concatenate(probabilities), np.concatenate(labels).astype(int), row_ids


def train_anchor(
    model: HumanAnchor, train_loader, validation_loader, config: Dict[str, object], device: torch.device,
    seed: int, pos_weight: float,
) -> Tuple[HumanAnchor, List[Dict[str, float]]]:
    seed_everything(seed)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    best_state, best_ap, stale, history = None, -np.inf, 0, []
    for epoch in range(int(config["epochs"])):
        model.train()
        losses = []
        for step, batch in enumerate(train_loader):
            if config.get("max_steps_per_epoch") is not None and step >= int(config["max_steps_per_epoch"]):
                break
            batch = move_batch(batch, device)
            loss = classification_loss(model(batch)["logit"], batch["label"], pos_weight)  # type: ignore[arg-type]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip_norm"]))
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        probability, labels, _ = predict(model, validation_loader, device)
        ap = float(average_precision_score(labels, probability))
        history.append({"epoch": epoch + 1, "training_loss": float(np.mean(losses)), "validation_auprc": ap})
        if ap > best_ap + float(config["minimum_improvement"]):
            best_ap, best_state, stale = ap, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= int(config["early_stopping_patience"]):
                break
    if best_state is None:
        raise RuntimeError("Anchor training produced no checkpoint")
    model.load_state_dict(best_state)
    return model, history


def train_residual(
    model: ResidualTransferOR, human_loader, mouse_loader, validation_loader, policy_gates: torch.Tensor,
    config: Dict[str, object], device: torch.device, seed: int, human_pos_weight: float, mouse_pos_weight: float,
) -> Tuple[ResidualTransferOR, List[Dict[str, float]]]:
    seed_everything(seed)
    model.to(device)
    gates = policy_gates.to(device).detach()
    model.gate_logits.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.weight_parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    mouse_iterator = iter(mouse_loader) if mouse_loader is not None else None
    best_state, best_ap, stale, history = None, -np.inf, 0, []
    for epoch in range(int(config["epochs"])):
        model.train()
        losses = []
        for step, human_batch in enumerate(human_loader):
            if config.get("max_steps_per_epoch") is not None and step >= int(config["max_steps_per_epoch"]):
                break
            human_batch = move_batch(human_batch, device)
            loss = classification_loss(model(human_batch, "human", gates)["logit"], human_batch["label"], human_pos_weight)  # type: ignore[arg-type]
            if mouse_loader is not None:
                mouse_batch, mouse_iterator = _next(mouse_iterator, mouse_loader)
                mouse_batch = move_batch(mouse_batch, device)
                mouse_loss = classification_loss(model(mouse_batch, "mouse", gates)["logit"], mouse_batch["label"], mouse_pos_weight)  # type: ignore[arg-type]
                loss = loss + float(config["mouse_loss_weight"]) * mouse_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.weight_parameters(), float(config["gradient_clip_norm"]))
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        probability, labels, _ = predict(model, validation_loader, device, gates=gates)
        ap = float(average_precision_score(labels, probability))
        history.append({"epoch": epoch + 1, "training_loss": float(np.mean(losses)), "validation_auprc": ap})
        if ap > best_ap + float(config["minimum_improvement"]):
            best_ap, best_state, stale = ap, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= int(config["early_stopping_patience"]):
                break
    if best_state is None:
        raise RuntimeError("Residual training produced no checkpoint")
    model.load_state_dict(best_state)
    return model, history


def counterfactual_search(
    model: ResidualTransferOR, human_weight_loader, mouse_loader, human_meta_loader,
    config: Dict[str, object], device: torch.device, seed: int,
    human_pos_weight: float, mouse_pos_weight: float,
) -> tuple[np.ndarray, List[Dict[str, float]]]:
    """Learn gates only through the effect of one virtual mouse update on held-out human loss."""
    seed_everything(seed)
    model.to(device)
    weight_optimizer = torch.optim.AdamW(model.weight_parameters(), lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]))
    gate_optimizer = torch.optim.Adam([model.gate_logits], lr=float(config["gate_learning_rate"]))
    mouse_iterator, meta_iterator = iter(mouse_loader), iter(human_meta_loader)
    history: List[Dict[str, float]] = []
    warmup, search_epochs = int(config["warmup_epochs"]), int(config["search_epochs"])

    for epoch in range(warmup + search_epochs):
        model.train()
        causal_deltas, weight_losses = [], []
        for step, human_batch in enumerate(human_weight_loader):
            if config.get("max_steps_per_epoch") is not None and step >= int(config["max_steps_per_epoch"]):
                break
            human_batch = move_batch(human_batch, device)
            mouse_batch, mouse_iterator = _next(mouse_iterator, mouse_loader)
            mouse_batch = move_batch(mouse_batch, device)

            if epoch >= warmup:
                meta_batch, meta_iterator = _next(meta_iterator, human_meta_loader)
                meta_batch = move_batch(meta_batch, device)
                gates = model.gate_probabilities()
                shared = model.shared_named_parameters()
                source_loss = classification_loss(model(mouse_batch, "mouse", gates)["logit"], mouse_batch["label"], mouse_pos_weight)  # type: ignore[arg-type]
                gradients = torch.autograd.grad(source_loss, [p for _, p in shared], create_graph=True)
                virtual = {name: p - float(config["virtual_mouse_lr"]) * grad for (name, p), grad in zip(shared, gradients)}
                detached_gates = gates.detach()
                # Use deterministic meta forwards; otherwise two dropout masks
                # masquerade as a counterfactual improvement.
                model.eval()
                with torch.no_grad():
                    before = classification_loss(model(meta_batch, "human", detached_gates)["logit"], meta_batch["label"], human_pos_weight)  # type: ignore[arg-type]
                after_logit = functional_call(model, virtual, (meta_batch, "human", detached_gates))["logit"]
                after = classification_loss(after_logit, meta_batch["label"], human_pos_weight)  # type: ignore[arg-type]
                probabilities = model.gate_probabilities()
                sparse = probabilities.mean()
                binary = (probabilities * (1.0 - probabilities)).mean()
                # Divide by the virtual step size so the causal signal is not
                # numerically swamped by regularization when virtual_mouse_lr is small.
                causal_objective = (after - before.detach()) / float(config["virtual_mouse_lr"])
                gate_loss = causal_objective + float(config["sparsity_weight"]) * sparse + float(config["binary_weight"]) * binary
                gate_optimizer.zero_grad(set_to_none=True)
                gate_loss.backward()
                nn.utils.clip_grad_norm_([model.gate_logits], float(config["gradient_clip_norm"]))
                gate_optimizer.step()
                causal_deltas.append(float((before - after.detach()).cpu()))
                model.train()

            gates_for_weights = (model.gate_probabilities().detach() if epoch >= warmup else torch.full_like(model.gate_logits, 0.5))
            human_loss = classification_loss(model(human_batch, "human", gates_for_weights)["logit"], human_batch["label"], human_pos_weight)  # type: ignore[arg-type]
            mouse_loss = classification_loss(model(mouse_batch, "mouse", gates_for_weights)["logit"], mouse_batch["label"], mouse_pos_weight)  # type: ignore[arg-type]
            weight_loss = human_loss + float(config["mouse_loss_weight"]) * mouse_loss
            weight_optimizer.zero_grad(set_to_none=True)
            weight_loss.backward()
            nn.utils.clip_grad_norm_(model.weight_parameters(), float(config["gradient_clip_norm"]))
            weight_optimizer.step()
            weight_losses.append(float(weight_loss.detach().cpu()))

        probs = model.gate_probabilities().detach().cpu().numpy()
        history.append({
            "epoch": epoch + 1, "stage": "search" if epoch >= warmup else "warmup",
            "weight_loss": float(np.mean(weight_losses)),
            "causal_meta_improvement": float(np.mean(causal_deltas)) if causal_deltas else float("nan"),
            "gate_probability_mean": float(probs.mean()), "selected_at_0.5": int((probs >= 0.5).sum()),
        })
    return model.gate_probabilities().detach().cpu().numpy(), history
