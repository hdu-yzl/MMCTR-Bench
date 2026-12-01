# Analysis

Run from the repository root. Defaults: AntM2C, seed 2025, GPU 0.
Prepare [QARM/PSRQ quantizers](../../../configs/models/README.md#quantizers) before using those models.

## Usage

Alignment and fusion support multimodal models; cold-start and robustness support all registered models.
Cold-start uses AntM2C or EB-NeRD; the other experiments support all four datasets.

```bash
python -m mmctr.analysis.alignment.run --model dmf --method cosine --lr 1e-3 --l2 1e-5
python -m mmctr.analysis.fusion.run --model make --method maf --lr 1e-4 --dropout 0.1
python -m mmctr.analysis.cold_start.run --model psrq --regime both --batch-size 512
python -m mmctr.analysis.robustness.run --model simcen --probability 0.3 --lr 1e-4
```

## Experiment Options

| Experiment | Options |
|---|---|
| Alignment | `--method kl/infonce/cosine/mmd/adv`; optional `--weight 0.001/0.005/0.01/0.05/0.1` (otherwise selected on validation). |
| Fusion | `--method cat/dmf/dta/fq-former/lmf/maf/mtfn/simcen/src`; optional `--operator-config` YAML for fusion settings. |
| Cold start | `--regime few/zero/both` (default: `both`). |
| Robustness | `--probability 0.1/0.3/0.5/0.7`; optional `--modalities text image` and `--mask-seed` (default: 2025). |

## Common Options

Parameter priority: command line > `--config` > model YAML. Treatment and control use the same parameter overrides.

| Option | Usage |
|---|---|
| `--model` | Required; see the [model list](../../../configs/models/README.md#models). |
| `--dataset` | `antm2c`, `microlens`, `tiktok`, or `ebnerd`. |
| `--lr`, `--l2`, `--dropout` | Learning rate (>0), weight decay (≥0), dropout ([0, 1)). |
| `--batch-size`, `--max-epochs`, `--early-stop-patience` | Batch size, training limit and early stopping; positive integers. |
| `--seed`, `--cuda`, `--num-threads` | Defaults: 2025, 0, 1; `--cuda -1` selects CPU. |
| `--config` | YAML overrides with `model` and/or `training` mappings. |
| `--model-config-dir`, `--dataset-config` | Custom model directory or dataset catalog. |
| `--output-root`, `--run-id` | Output directory (default: `outputs/analysis`) and optional unique run name. |

```bash
python -m mmctr.analysis.fusion.run --dataset tiktok --model make --method maf \
  --lr 1e-3 --l2 1e-5 --dropout 0.1 --batch-size 512 \
  --max-epochs 20 --early-stop-patience 5 --cuda 0
```

## Tuning

Tune parameters for the best validation AUC, then run analysis with the saved settings.
Select parameters using validation scores only; analysis commands do not update model YAMLs.

```bash
bash scripts/tune.sh --datasets antm2c --models make --max-trials 20 --max-gpu-hours 4 --cuda 0
python -m mmctr.analysis.fusion.run --dataset antm2c --model make --method maf
```

## Outputs

Results: `outputs/analysis/<experiment>/<dataset>/<model>/<run-id>/result.json` and `result.csv`.
Fusion reports identify structural adaptations; cold-start reports use `null` AUC for empty or single-class subsets.

Efficiency measurements are available through the Python API in [efficiency.py](efficiency.py).
