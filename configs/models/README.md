# Model Parameters

Edit `configs/models/<dataset>/<model>.yaml` to set model and training parameters.
Each dataset directory contains 23 CTR model files and `rq.yaml` for RQ pretraining.

| Key | Contents |
|---|---|
| `model` | Model parameters for this dataset |
| `training` | Learning rate, weight decay, batch size, optimizer, epochs and patience |
| `pretraining` | Independent PSRQ quantizer training settings, in `psrq.yaml` only |
| `selection` | Validation-selection record, or `{}` for defaults |

Files also record the schema version, dataset and model; selected parameters include the data fingerprint.
Explicit Trainer and tuning-candidate overrides take precedence over the file.

## Check a Configuration

Validate a training configuration or list the available models:

```bash
"$MMCTR_PYTHON" -m mmctr.cli validate-config --config configs/models/tiktok/dmf.yaml
"$MMCTR_PYTHON" -m mmctr.cli list-models
```

## Tune Parameters

Budgets apply to each dataset/model pair, processed sequentially on the selected device.
The default is 50 attempts or 50 GPU-hours; `--max-hours` also limits CPU searches.

```bash
bash scripts/tune.sh --datasets tiktok --models dmf,simcen \
  --max-trials 20 --max-gpu-hours 4 --cuda 0
bash scripts/tune.sh --datasets all --models paper --dry-run
```

Successful tuning writes the validation winner back after its final test succeeds; failed searches leave the file unchanged.
Use `--no-write-back` to retain the current file, and see the [search protocol](../../docs/benchmark-protocol.md#tuning) for selection and budget details.

## Use Another Parameter Directory

Pass `--model-config-dir` to `train`, `tune` or `scripts/tune.sh` to use another complete parameter directory.
New searches retain unsampled settings, so finish tuning before starting a batch that should use the updated files.

```bash
cp -r configs/models .tmp/model-params
"$MMCTR_PYTHON" -m mmctr.cli train --dataset-name tiktok --model-name dmf \
  --model-config-dir .tmp/model-params --cuda 0
```

## Quantizers and Run Settings

RQ reads `model` and `training`; PSRQ reads `model` and `pretraining`, which CTR tuning preserves.
PSRQ's `quantizer_dropout` belongs to the frozen quantizer, while `dropout` controls the CTR model.

Run defaults are seed 2025, GPU 1 and output root `outputs/`; shell launchers default to GPU 0.
Quantizer artifacts are shared under `outputs/quantization/artifacts/`, independently of the CTR output root.
