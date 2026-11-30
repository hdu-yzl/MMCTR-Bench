# Analysis

Each run selects one model, dataset and seed; defaults are AntM2C, seed 2025 and GPU 0.
Run from the repository root after the main [environment setup](../../../README.md#requirements).

```bash
"$MMCTR_PYTHON" -m mmctr.analysis.alignment.run --model dmf --method cosine
"$MMCTR_PYTHON" -m mmctr.analysis.fusion.run --model make --method maf
"$MMCTR_PYTHON" -m mmctr.analysis.cold_start.run --model psrq
"$MMCTR_PYTHON" -m mmctr.analysis.robustness.run --model simcen --probability 0.3
```

## Experiments

Choose one family below; alignment and fusion require multimodal models, while cold-start and robustness accept all registered models.
Prepare dataset-matched quantizers before using QARM or PSRQ.

| Family | Settings | Evaluation |
|---|---|---|
| [Alignment](alignment/README.md) | `kl`, `infonce`, `cosine`, `mmd`, `adv` | Select the loss coefficient on validation; compare with a native control. |
| [Fusion](fusion/README.md) | `cat`, `dmf`, `dta`, `fq-former`, `lmf`, `maf`, `mtfn`, `simcen`, `src` | Compare one operator with a native control; record structural adaptations. |
| [Cold start](cold_start/README.md) | AntM2C/EB-NeRD; `--regime few`, `zero`, or `both` | Evaluate the same selected weights on full and subset test populations. |
| [Robustness](robustness/README.md) | `--probability 0.1`, `0.3`, `0.5`, or `0.7` | Retrain with missing modalities and compare with a complete-input control. |

## Settings

Use `--dataset`, `--seed`, `--cuda` (`-1` for CPU), and `--dry-run`; `--help` lists all options.
Runs read `configs/models/<dataset>/<model>.yaml`. Select another parameter root with
`--model-config-dir` or dataset catalog with `--dataset-config`.
For per-run overrides, `--config` accepts a YAML file containing `model` and/or `training` mappings.

## Selection and outputs

Freeze baseline settings with the regular tuner first: alignment selects only its coefficient, and other families use fixed settings with validation early stopping.
Paired runs train their controls independently with the same seed and budget; test results never select parameters, and selected weights stay in memory.

Results are saved to `outputs/analysis/<family>/<dataset>/<model>/<run-id>/`; existing run IDs cannot be overwritten.
Each arm stores its run files directly under `treatment/<run-id>/` or `control/<run-id>/`. Fixed settings use one training run per arm; only searches create trial histories and frozen-selection files. The final report includes each arm’s validation selection and metrics.

`protocol.json` records settings and source/data fingerprints; `result.json` and `result.csv` contain metrics and comparisons, and `status.json` records completion or failure.

| Result field | Meaning |
|---|---|
| `relative_change_percent` | Positive means improvement relative to the comparator AUC. |
| `relative_drop_percent` | Positive means degradation relative to the comparator AUC. |
| Subset AUC `null` | Empty or single-class subset; counts and the reason are retained. |

## Efficiency

[efficiency.py](efficiency.py) provides the Python timing API with warm-up, CUDA synchronization and report serialization.
Use a fixed batch size, device and measurement window when comparing models.
