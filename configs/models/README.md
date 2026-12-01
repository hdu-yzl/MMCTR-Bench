# Model Parameters

Edit `configs/models/<dataset>/<model>.yaml`; for example, `configs/models/tiktok/dmf.yaml`.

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

## Tuning

Select parameters by validation AUC and save them to the dataset/model YAML after final testing.
Search ranges are in [model_search.py](../../src/mmctr/experiments/model_search.py); budgets apply to each dataset/model pair.

```bash
bash scripts/tune.sh --datasets tiktok --models dmf,simcen \
  --max-trials 20 --max-gpu-hours 4 --cuda 0
```

## Quantizers

Prepare QARM/PSRQ artifacts before single-model training or tuning; batch training prepares them automatically.
Artifacts go to `outputs/quantization/artifacts/`; `rq.yaml` and PSRQ's `pretraining` section control fitting.

```bash
python -m mmctr.quantization.ensure --dataset-name tiktok --cuda 0
```

## Options

| Option | Usage |
|---|---|
| `--model-config-dir` | Read model parameters from another directory; tuning also writes there. |
| `--strict-data-match` | For `mmctr train`: require the current data to match parameter-selection provenance. |
