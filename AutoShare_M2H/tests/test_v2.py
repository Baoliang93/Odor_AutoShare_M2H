import copy

import torch

from autoshare.model import MODULES, HumanAnchor, ResidualTransferOR, policy_from_modules, random_matched_policy


def fake_batch(batch_size=3, length=12):
    atom_type = torch.tensor([6, 8] * batch_size)
    graph_index = torch.arange(batch_size).repeat_interleave(2)
    return {
        "graph": {"atom_type": atom_type, "atom_aux": torch.zeros(batch_size * 2, 6), "edge_index": torch.empty(2, 0, dtype=torch.long),
                  "edge_type": torch.empty(0, dtype=torch.long), "graph_index": graph_index, "num_graphs": torch.tensor(batch_size)},
        "module_tokens": {m: torch.randint(1, 20, (batch_size, length)) for m in MODULES},
        "module_masks": {m: torch.ones(batch_size, length, dtype=torch.bool) for m in MODULES},
        "label": torch.tensor([0., 1., 0.]), "row_id": [str(i) for i in range(batch_size)],
    }


def test_zero_gate_is_exact_anchor_in_eval_mode():
    torch.manual_seed(7)
    anchor = HumanAnchor(hidden_dim=24, mpnn_layers=1, dropout=0.0).eval()
    model = ResidualTransferOR(copy.deepcopy(anchor), rank=4, dropout=0.0).eval()
    batch = fake_batch()
    expected = anchor(batch)["logit"]
    actual = model(batch, "human", torch.zeros(len(MODULES)))["logit"]
    assert torch.allclose(expected, actual, atol=1e-7)


def test_only_fifteen_global_gates_and_private_anchor():
    model = ResidualTransferOR(HumanAnchor(hidden_dim=24, mpnn_layers=1, dropout=0.0), rank=4, dropout=0.0)
    assert tuple(model.gate_logits.shape) == (15,)
    assert all(not p.requires_grad for p in model.anchor.parameters())
    assert all(name.startswith("adapters.") for name, _ in model.shared_named_parameters())


def test_matched_random_policy_has_same_size():
    policy = policy_from_modules(("tm3", "tm6", "tm7"))
    random_policy = random_matched_policy(policy, 9)
    assert sum(random_policy["selected"]) == 3
