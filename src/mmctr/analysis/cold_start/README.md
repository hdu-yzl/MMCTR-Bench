# Mixed user-item cold start

```bash
"$MMCTR_PYTHON" -m mmctr.analysis.cold_start.run --model psrq --dataset antm2c
```

`--regime both` is the default; use `few` or `zero` for one population. Train once on
the complete training set, select on the complete validation set, then evaluate the
same selected weights on full test and the requested subsets, without fine-tuning.

Cold-start experiments are enabled **only for AntM2C and EB-NeRD**. Use
`--dataset antm2c` or `--dataset ebnerd`; TikTok and MicroLens are rejected before training.

TikTok has sparse positive feedback for most users, and the current MicroLens input
has only one positive target per user. Their negative candidates are obtained through
negative sampling (TikTok 1:5; MicroLens input 1:3). Counting these negatives inflates
support, while counting positives alone can produce unstable or single-class cold
subsets. To avoid additional sampling-induced error, both datasets are excluded from
cold-start experiments. Alignment, fusion and robustness still support them.

For the two enabled datasets, the counting protocol is
`paper-union-positive-sampled-v4` with `support_basis=train_candidate_rows`:

- Count observed training candidate rows; repeated history contexts do not add counts.
- Few-shot: both user and item have nonzero training support counts, and either
  count is less than 5. Thus neither endpoint may be a zero-interaction entity.
- Zero-shot: either user or item is absent from the dataset-specific training graph. Items appearing
  in valid training histories count as seen, even without counted candidate occurrences.
- These subsets are disjoint. A history-only item with zero candidate occurrences
  is excluded from few-shot but is not graph-unseen; the subsets need not cover test.
- Unseen IDs are remapped after feature gathering to distinct shared user/item OOV
  rows initialized to zero. Padding, available non-ID vectors and context stay intact.
  The full-test comparator applies exactly the same OOV policy.

The threshold/union definition is fixed, not selected on validation or test outcomes.
Empty and single-class subsets retain sample/entity/class counts and a reason; no
invented AUC is written. `relative_drop_percent` compares with the same model's full test.

Optional statistics-only preparation:

```bash
"$MMCTR_PYTHON" -m mmctr.analysis.cold_start.prepare --dataset antm2c \
  --output outputs/analysis/antm2c-cold-populations.json
```

This reads train support plus val/test identities and labels, writes counts and the
data fingerprint, and neither trains nor changes data. No separate preparation is
required before `run`. See [shared options and outputs](../README.md).

`prepare` remains a read-only statistics tool for all four datasets. TikTok/MicroLens
counts from it are diagnostic evidence only, not enabled cold-start experiments or
paper results.
