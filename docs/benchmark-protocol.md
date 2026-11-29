# Training and Evaluation

Fit on training data and select checkpoints and hyperparameters by validation AUC.
Freeze the configuration and weights before evaluating test AUC and LogLoss.

## Training

Run one model or a subset using its saved [model parameters](../configs/models/README.md).
Batch training runs each selected model once, using seed 2025 by default; add `--dry-run` to preview commands.

```bash
bash scripts/train_model.sh --dataset tiktok --model dmf --gpu 0
bash scripts/train_all_models.sh --dataset tiktok --models dmf,qarm,psrq --gpus 0,1
```

For a different seed, CPU execution (`--cuda -1`), validation-only runs or memory-only checkpoints, use the CLI directly:

```bash
"$MMCTR_PYTHON" -m mmctr.cli train --dataset-name tiktok --model-name dmf \
  --seed 2026 --cuda 0 --no-checkpoints
"$MMCTR_PYTHON" -m mmctr.cli train --help
```

## Quantizers

Batch training checks QARM/PSRQ artifacts and fits missing or incompatible ones before starting CTR workers; valid artifacts are reused, and preparation failure stops the batch.
Single-model QARM/PSRQ training and tuning require prepared artifacts, so run the check below first; the second command deliberately refits both quantizers.

```bash
"$MMCTR_PYTHON" -m mmctr.quantization.ensure --dataset-name tiktok --cuda 0
bash scripts/pretrain_quantizers.sh --dataset tiktok --gpu 0
```

RQ uses `rq.yaml` and runs on CPU; PSRQ uses `psrq.yaml`'s `pretraining` settings and the first selected GPU.
Preparation is locked per dataset, QARM refits only affected modalities, and artifacts are stored in `outputs/quantization/artifacts/`.

## Tuning

Install the `optuna` extra and choose a budget for each dataset/model pair; pairs run sequentially.
Use `--models paper` for the 21 paper models, `--models all` for all 23 CTR models, or `--dry-run` to preview the search.

```bash
bash scripts/tune.sh --datasets tiktok,ebnerd --models dmf,simcen \
  --max-trials 20 --max-gpu-hours 4 --cuda 0
"$MMCTR_PYTHON" -m mmctr.cli tune --dataset-name tiktok --model-name dmf \
  --study-id tiktok-dmf-search --cuda 0 --no-write-back
```

### Selection and Saved Parameters

Tuning selects the highest validation AUC, keeps the first candidate on ties, and tests the selected weights once without retraining.
After a successful final test, it writes model/training parameters and validation provenance to `configs/models/<dataset>/<model>.yaml`; test metrics never enter that file or affect selection.

Use `--no-write-back` to keep the existing file; failed searches leave it unchanged.
New searches retain unsampled parameters, ordinary training checks the saved data fingerprint, and each direct CLI search needs a fresh `--study-id`, including after failures.

### Budgets

The default limit is 50 attempted trials or 50 allocated GPU-hours, whichever comes first.
Search history records failed/interrupted trials, timing, cumulative usage and the stopping reason.

| Option | Meaning |
|---|---|
| `--max-trials` | Attempt limit, including failed and interrupted trials |
| `--max-gpu-hours` | Sum of single-GPU trial wall time, including setup, training, validation and cleanup |
| `--max-hours` | Trial time limit on CPU or GPU; CPU work consumes no GPU-hours |

Time limits are checked between batches and after fitting, so in-flight work can overrun the limit; interrupted trials cannot win.
Final test evaluation is outside the search budget, and a search with no completed trial fails without testing or updating parameters.

### Search Space

Optuna samples categorical values with replacement using search seed 2025, independently of the training seed; repeated combinations are allowed.
All models use the shared space below, plus their model-specific settings from [model_search.py](../src/mmctr/experiments/model_search.py).

| Hyperparameter | Values |
|---|---|
| Learning rate (`training.lr`) | 0.001, 0.0001, 0.00001 |
| Weight decay (`training.l2`) | 0.00001, 0.000001, 0.0000001 |
| Dropout (`model.dropout`) | 0, 0.1, 0.2, 0.3, 0.5 |

| Model | Additional parameters and values |
|---|---|
| DCN | `cross_num`: [3, 4, 5] |
| LMF | `rank`: [3, 5, 7, 10]; `fusion_dim`: [32, 64, 128] |
| Diff-MSIN | `lambda1`, `lambda2`: [0.001, 0.01, 0.1, 0.5]; `T`: [3, 5, 7, 10]; `num_cross_layers`: [3, 4, 5]; `heads`: [1, 2, 4] |
| MARN | `lambda0`: [0.001, 0.01, 0.05, 0.1, 0.5] |
| DMF | `tier_num`: [10, 20, 30, 50]; `attention_dim`: [32, 64, 128]; `num_buckets`: [30, 50, 70]; `alpha`: [0.05, 0.1, 0.3, 0.5] |
| SimCEN | `hidden_unit`: [[480, 480, 480]]; `cl_temperature`, `alpha`: [0.05, 0.1, 0.3, 0.5] |
| MAKE | `tier_num`: [10, 20, 30, 50] |
| EM3 | `query_num`: [3, 5, 7, 10]; `cic_tau`, `cic_weight`: [0.05, 0.1, 0.3, 0.5] |
| GMMF | `lambdas`: all image/text/audio weights jointly 0.1 or jointly 0.3; `N`: [1, 2, 3]; `lr_disc`, `lr_gen`: [0.0001, 0.00001, 0.000001, 0.0000001] |
| QARM | `cross_num`: [3, 4, 5] |

Shared draws are paired across models; model-specific draws use a separate stream with seed 2026, and both share one budget.
Unsampled settings stay at the values in the model file; GMMF uses the selected L2 in all optimizer phases and ignores reconstruction weights for absent modalities.

SimCEN excludes hidden widths 512 and 128 because its three-way experts require widths divisible by three.
Structured choices are sampled by index and saved as actual lists or mappings; excluded choices and reasons are recorded in search metadata.

### Custom Candidates

Pass `--candidates` with fixed model controls or an explicit candidate list for an exploratory search.
Fixed controls cannot override searched parameters, including dataset-scoped overrides; explicit lists are labeled `explicit_candidates` and use the same budget limits.

```bash
"$MMCTR_PYTHON" -m mmctr.cli tune --dataset-name tiktok --model-name dmf \
  --study-id tiktok-dmf-variant --cuda 0 \
  --candidates configs/experiments/tuning.example.yaml --no-write-back
```

### Quantizer Search Settings

CTR tuning uses frozen quantizers and does not search their pretraining parameters.
The original ranges are retained in `PRETRAINING_SEARCH_SPACES` for separate pretraining experiments.

| Pretrainer | Original ranges (not sampled by CTR tuning) |
|---|---|
| RQ | `n_levels`: [2, 3, 4]; `codebook_size`: [256, 512, 1024]; `batch_size`: [256, 512, 1024]; `n_init`: [3, 5, 10]; `max_iter`: [10, 20, 30] |
| PSRQ | `n_levels`: [2, 3, 4, 5]; `codebook_size`: [256, 512, 1024, 2048]; `quant_loss_weight`: [0.5, 1.0, 2.0]; `mu`: [0.25, 0.5, 0.99]; `batch_size`: [512, 1024, 2048] |

Pretraining requires `batch_size >= codebook_size` and compatible artifacts for the CTR model.
PSRQ's searched CTR `dropout` is separate from `quantizer_dropout`, which must match the frozen artifact.

## Results

Each run saves its configuration, metadata, metrics and summary under `outputs/training/<dataset>/<model>/<run_id>/`; tuning records are under `outputs/tuning/`.
Keep per-seed scores and data fingerprints when reporting results.

The [README tables](../README.md#reference-results) report mean ± sample standard deviation (`ddof=1`) for 21 models and seeds 2025–2029.
They use canonical-v1 for AntM2C/MicroLens/TikTok and canonical-v4 for EB-NeRD (history length 5, ID width 16, 10% of local-test impressions); see [dataset splits](data.md).
