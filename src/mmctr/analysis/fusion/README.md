# Fusion compatibility

```bash
"$MMCTR_PYTHON" -m mmctr.analysis.fusion.run --model make --method maf --dataset antm2c
```

Choose **one** operator: `cat`, `dmf`, `dta`, `fq-former`, `lmf`, `maf`, `mtfn`, `simcen`,
or `src`. One invocation independently trains the intervention and native control,
selects each checkpoint on validation AUC, then reports test AUC change. Fixed model
and optimization settings are shared; `--operator-config operator.yaml` supplies
explicit operator settings. Operator defaults are in `operators.py`; dimensions are
adapted with linear layers where required (including attention head divisibility).

## Which model structure is retained

`trainer.py` first uses native module replacement for local operators (all except
DTA/DMF) on DNN-MM, DNN-MM-Seq, LMF, MTFN, MAKE, NAML, MARN, EM3, Diff-MSIN,
M3SRec and MB. All modules outside the selected fusion sites are the actual production
objects, and output adapters preserve downstream widths. Native auxiliary objectives
remain, and replacement-operator losses are collected. NAML/MB replacement attention
weights are unavailable and must not be interpreted as learned modality importance.

Other combinations use explicitly permitted structural adaptations, grouped by the
model component they retain:

| Adapter file | Retained components / deviations |
|---|---|
| `adapters.py` | DMF/MAKE retain similarity tiers; DMF fusion uses projected content and a changed fusion path, while retaining direct target-ID input. NAML/EM3 retain attention/CIC where compatible. GMMF/SimCEN and sequence-fusion LMF/MTFN use a shared analysis backbone, not their original GAN/experts. DNN reference variants use this wrapper for DTA/DMF. |
| `sequence_adapters.py` | MMMLP retains mixers for local fusion but changes widths; sequential fusion bypasses mixers. M3SRec retains attention/experts but adapts the sequence-fusion boundary. |
| `quantized_adapters.py` | QARM/PSRQ retain frozen quantizers and QARM Cross+Deep / PSRQ joint-code components. Heads are resized; PSRQ history cross-attention is replaced by pooling/fusion. Direct PSRQ target-ID input is preserved. |
| `pooled_adapters.py` | MB retains scores/balancing. PAMD retains target pair disentanglement; sequential operators replace the history pair branch. For SRC with only one modality pair, the ID vector is a second fusion input. |
| `expert_adapters.py` | MARN and Diff-MSIN retain their specific/shared branches. Sequence operators can change history integration; Diff-MSIN applies them to an already pooled one-step sequence. |

`result.json` and resolved run configs record `structure_policy`, and distinguish
`pure_fusion_ablation: true` from adapted comparisons. Adapted comparisons **cannot be
attributed solely to the fusion operator**. Report them as architecture-adapted comparisons.
The native comparator uses the production model with its candidate-ID prediction head.

The wrappers import production components; they are never registered as main-table
models. `numerical_stability.py` computes BatchNorm moments in float64 for adapted
Diff-MSIN/MTFN predictors to avoid overflow; learned parameters remain float32.

See [shared options and outputs](../README.md).
