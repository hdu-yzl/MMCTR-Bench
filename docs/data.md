# Data Preparation

Download inputs from the original providers and follow the [file layouts](../data/README.md).
Run the commands below from the repository root after [activating the environment](../README.md#requirements).

| Dataset | Processed directory | Train / validation / test rows |
|---|---|---:|
| [AntM2C](#antm2c) | `data/processed/antm2c/canonical-v1/` | 8,536,558 / 721,500 / 1,932,927 |
| [MicroLens](#microlens) | `data/processed/microlens/canonical-v1/` | 2,880,000 / 360,000 / 360,000 |
| [TikTok](#tiktok-canonical-v1) | `data/processed/tiktok/canonical-v1/` | 357,246 / 18,306 / 36,780 |
| [EB-NeRD](#eb-nerd) | `data/processed/ebnerd/canonical-v4/` | 2,325,624 / 260,123 / 292,271 |

## AntM2C

Download from [ATEC](https://www.atecup.cn/OfficalDataSet); see Huan et al., *Exploring Multi-Scenario Multi-Modal CTR Prediction with a Large-Scale Dataset*, SIGIR 2024.
The command below converts existing split TFRecords and shared `text_feature.npy` / `image_feature.npy` arrays; set `ANTM2C_TFRECORD_DIR` to their directory and allow about 161 GiB for output.

```bash
"$MMCTR_PYTHON" -m mmctr.data.datasets.antm2c.canonical \
  --source-dir "$ANTM2C_TFRECORD_DIR" --output-dir data/processed/antm2c/canonical-v1
```

Titles and images are stored per item; service, query, bill, entity and time features are stored per interaction, with histories restricted to earlier positive events.
Train ends at 2023-08-03 00:00:00, validation ends at 2023-08-05 00:00:00, and test covers later events; see [raw inputs and encoders](../data/raw/antm2c/README.md) for raw-event processing.

## MicroLens

Download from [MicroLens](https://github.com/westlake-repl/MicroLens); see Ni et al., *A Content-Driven Micro-Video Recommendation Dataset at Scale*, CIKM 2025.
The converter reads two Parquet files with upstream BERT/CLIP features, keeps up to five history items and splits interactions 80/10/10 with seed 42.

```bash
"$MMCTR_PYTHON" - <<'PY'
from pathlib import Path
from mmctr.data.datasets.microlens.preprocessing import prepare_microlens

prepare_microlens(Path("data/raw/microlens"), Path("data/processed/microlens/canonical-v1"))
PY
```

## TikTok canonical-v1

Download the splits and text/image/audio features from [HKUDS/MMSSL](https://github.com/HKUDS/MMSSL); see Wei et al., *Multi-Modal Self-Supervised Learning for Recommendation*, WWW 2023.
The converter retains the supplied splits and adds five deterministic negatives per positive, excluding items observed by that user in any supplied split.

```bash
"$MMCTR_PYTHON" - <<'PY'
from pathlib import Path
from mmctr.data.datasets.tiktok.preprocessing import prepare_tiktok

prepare_tiktok(Path("data/raw/tiktok"), Path("data/processed/tiktok/canonical-v1"))
PY
```

Histories follow source list order: validation inherits train history, and test inherits train and validation history; reliable timestamps are unavailable, so this is not a verified chronological order.
The emitted data has 412,332 CTR rows, 9,308 distinct users and 6,710 distinct target items.

| Split | CTR rows | Positives | Negatives | Users | Target items |
|---|---:|---:|---:|---:|---:|
| Train | 357,246 | 59,541 | 297,705 | 9,298 | 6,710 |
| Validation | 18,306 | 3,051 | 15,255 | 3,051 | 6,176 |
| Test | 36,780 | 6,130 | 30,650 | 6,130 | 6,660 |

## EB-NeRD

Download [EB-NeRD small](https://recsys.eb.dk/dataset/) and arrange its seven Parquet files as shown in the [input layout](../data/raw/ebnerd/README.md).
The benchmark uses five history items, 16-dimensional ID embeddings, 768-dimensional text features and 1,024-dimensional image features.

### Prepare EB-NeRD

This command builds and verifies `canonical-v4`; rerunning with the same inputs and settings reuses validated stages.
Use new work/output directories when changing preprocessing settings, and pass the generated catalog through `--dataset-config` for a custom build.

```bash
"$MMCTR_PYTHON" -m mmctr.data.datasets.ebnerd --prepare \
  --raw-dir data/raw/ebnerd --output-dir data/processed/ebnerd/canonical-v4 \
  --work-dir .tmp/ebnerd-prepare \
  --sequence-length 5 --test-fraction 0.1 --sampling-seed 2025 \
  --config-output .tmp/ebnerd-prepare/catalog.yaml
```

### Splits and Features

Each displayed candidate becomes a binary CTR row; all candidates from an impression stay together, with no sampled negatives.
Evaluation uses candidate-level ROC-AUC and LogLoss on a local labeled holdout, not the official challenge test.

| Setting | Protocol |
|---|---|
| Train / validation | Sort official training impressions by timestamp and impression ID; split at the 90% timestamp boundary, keeping timestamp ties together. |
| Test | Sample 10% of official validation impressions without replacement, seed 2025: 24,465 impressions. |
| History | Last five clicks from the provider's fixed pre-split histories, left-padded with zeros. |
| Missing features | Zero-fill embeddings without dropping candidate rows or valid history positions. |
| ID fields | User/article IDs plus 19 categorical and 37 bucketed article, history and impression fields. |
| Vocabulary | Fit categories on training inputs only; numeric buckets have fixed edges. Missing, OOV and padding IDs are distinct. |

The loader returns the 56 extra fields as `attribute_ids` with shape `[B, 56, 16]`, where 16 is the maximum number of tokens per field.
Models embed these IDs with the shared table, mean-pool non-padding tokens per field, then use the target ID projection for pooled models or the user ID projection for sequence models.

## Local Data Paths

For processed data stored elsewhere, copy the template, fill in absolute paths and add `--use-local-data` to training.
Environment variables such as `MMCTR_TIKTOK_DATA_DIR` override the corresponding local setting.

```bash
cp configs/local/paths.example.yaml configs/local/paths.yaml
# Edit paths.yaml to point to your processed datasets.
bash scripts/train_model.sh --dataset tiktok --model dmf --gpu 0 --use-local-data
```

## Adding a Dataset Loader

Expose `dataset_name`, a `DatasetManifest`, and `iter_batches(split)` yielding `Batch` objects with explicit history masks, then register the loader.
Quantizers also need `get_multi_modal()` to read shared item features; keep source hashes, manifests, mappings and generated arrays with the local data.
