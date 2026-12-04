# Model Parameters

Default model and training parameters are stored in `configs/models/<dataset>/<model>.yaml`.
After tuning, save the chosen parameters in the corresponding YAML file to use them as defaults.

| Key | Contents |
|---|---|
| `model` | Model parameters, including dropout and layer sizes. |
| `training` | `lr`, `l2`, `batch_size`, `optim`, `max_epochs`, `early_stop_patience`. |
| `pretraining` | PSRQ quantizer training settings. |
| `selection` | Validation scores and parameter-selection record. |

```bash
python -m mmctr.cli validate-config --config configs/models/tiktok/dmf.yaml
bash scripts/train_model.sh --dataset tiktok --model dmf --gpu 0
```

## Models

| Group | Names |
|---|---|
| ID-only | `dnn`, `deepfm`, `din`, `autoint`, `dcn` |
| Multimodal | `mmmlp`, `diff_msin`, `dmf`, `make`, `m3srec`, `em3`, `psrq`, `qarm`, `naml`, `mb`, `lmf`, `simcen`, `mtfn`, `pamd`, `gmmf`, `marn` |
| DNN variants | `dnn_mm`, `dnn_mm_seq` |

## Quantizers

Prepare QARM/PSRQ artifacts before single-model training; batch training prepares them automatically.
Artifacts go to `outputs/quantization/artifacts/`; `rq.yaml` and PSRQ's `pretraining` section control fitting.

```bash
python -m mmctr.quantization.ensure --dataset-name tiktok --cuda 0
```

## Options

| Option | Usage |
|---|---|
| `--lr`, `--l2`, `--dropout` | Learning rate (>0), weight decay (≥0), dropout ([0, 1)). |
| `--batch-size`, `--max-epochs`, `--early-stop-patience` | Positive integers; omitted values come from model YAML. |
| `--optim` | `adam`, `adamw`, or `sgd`; model-specific restrictions still apply. |
| `--config` | Per-run YAML overrides; batch training applies them to all selected CTR models. |
| `--validation-only` | Train and validate without evaluating test. |
| `--model-config-dir` | Read model parameters from another directory (`mmctr train`). |
| `--strict-data-match` | For `mmctr train`: require the current data to match parameter-selection provenance. |
