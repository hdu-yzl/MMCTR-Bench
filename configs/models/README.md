# Model Parameters

Edit `configs/models/<dataset>/<model>.yaml` to change a model's settings.

| Key | Contents |
|---|---|
| `model` | Model parameters |
| `training` | Learning rate, weight decay, batch size, optimizer, epochs and patience |
| `pretraining` | PSRQ pretraining settings |
| `selection` | Optional record of validation-selected parameters |

## Models

| Group | Names |
|---|---|
| ID-only baselines | `dnn`, `deepfm`, `din`, `autoint`, `dcn` |
| Multimodal models | `mmmlp`, `diff_msin`, `dmf`, `make`, `m3srec`, `em3`, `psrq`, `qarm`, `naml`, `mb`, `lmf`, `simcen`, `mtfn`, `pamd`, `gmmf`, `marn` |
| Additional variants | `dnn_mm`, `dnn_mm_seq` |

Model references are in the benchmark paper. `rq.yaml` configures RQ pretraining.

## Tuning

```bash
bash scripts/tune.sh --datasets tiktok --models dmf,simcen \
  --max-trials 20 --max-gpu-hours 4 --cuda 0
```

Tuning selects by validation AUC and saves the winning parameters after final testing.
Use `--no-write-back` to keep existing parameters or `--dry-run` to preview commands.
Search ranges are defined in [model_search.py](../../src/mmctr/experiments/model_search.py).

## Quantizers

Prepare QARM/PSRQ artifacts before single-model training or tuning:

```bash
"$MMCTR_PYTHON" -m mmctr.quantization.ensure --dataset-name tiktok --cuda 0
```

Batch training prepares missing artifacts automatically. Artifacts are stored in
`outputs/quantization/artifacts/`; PSRQ pretraining settings are separate from CTR training.

## Options

- Validate a file: `mmctr validate-config --config configs/models/tiktok/dmf.yaml`.
- Use another parameter directory: `--model-config-dir <directory>`.
- Require matching parameter-selection data: `mmctr train --strict-data-match`.
