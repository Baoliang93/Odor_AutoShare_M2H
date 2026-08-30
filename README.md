# AutoShare-OR v2

This is a falsifiable, module-level cross-species transfer experiment using only M2OR.

## Core design

- Human-only is trained first and becomes a frozen anchor.
- Fifteen biological OR regions each receive one dataset-global gate and one low-rank residual adapter.
- A gate receives architecture gradient only through an unrolled counterfactual: whether one virtual mouse update lowers held-out human loss.
- Three independent inner group-aware partitions vote on the final module policy.
- The policy discovered with real mouse labels is frozen and reused unchanged for real mouse, no mouse, within-molecule label shuffle, and global label shuffle.
- Molecule encoder is fixed and shared; output heads are species-private. No sample-level gates or contrastive loss are used.

## Run

```bash
conda activate ordor
bash run_autoshare_v2.sh smoke
bash run_autoshare_v2.sh full
```

The screening run uses one seed. Do not make stability claims until a successful one-seed result is repeated with more seeds.
