# Data Preparation

Run from the repository root after [environment setup](../README.md#requirements).
Inputs: `data/raw/<dataset>/`; output: `data/processed/<dataset>/`.

The AntM2C, MicroLens and TikTok directories include reference manifests.
Run preprocessing even if `manifest.json` is already present. The first run builds
the arrays and writes a manifest for your inputs. Later runs reuse matching data.
If a prepared directory is incomplete, keep it for inspection and build in a fresh
directory using the [data path override](#data-paths).

## AntM2C

[ATEC](https://www.atecup.cn/OfficalDataSet): prepare the following TFRecords and feature arrays; allow about 161 GiB for the output.

```text
data/raw/antm2c/tfrecords/
├── train*.tfrecord
├── val*.tfrecord
├── test*.tfrecord
├── text_feature.npy
└── image_feature.npy
```

```bash
python -m mmctr.data.datasets.antm2c.canonical \
  --source-dir data/raw/antm2c/tfrecords --output-dir data/processed/antm2c
```

## MicroLens

[MicroLens](https://github.com/westlake-repl/MicroLens): place `train.parquet` and `item_feature.parquet` in `data/raw/microlens/`.

```bash
python - <<'PY'
from pathlib import Path
from mmctr.data.datasets.microlens.preprocessing import prepare_microlens

prepare_microlens(Path("data/raw/microlens"), Path("data/processed/microlens"))
PY
```

## TikTok

[TikTok](https://github.com/HKUDS/MMSSL): place `train.json`, `val.json`, `test.json`,
`text_feat.npy`, `image_feat.npy` and `audio_feat.npy` in `data/raw/tiktok/`.

```bash
python - <<'PY'
from pathlib import Path
from mmctr.data.datasets.tiktok.preprocessing import prepare_tiktok

prepare_tiktok(Path("data/raw/tiktok"), Path("data/processed/tiktok"))
PY
```

## EB-NeRD

[EB-NeRD](https://recsys.eb.dk/dataset/): extract the small dataset and embedding archives into this layout:

```text
data/raw/ebnerd/
├── ebnerd_small/
│   ├── articles.parquet
│   ├── train/behaviors.parquet
│   ├── train/history.parquet
│   ├── validation/behaviors.parquet
│   └── validation/history.parquet
└── artifacts/
    ├── Ekstra_Bladet_image_embeddings/image_embeddings.parquet
    └── google_bert_base_multilingual_cased/bert_base_multilingual_cased.parquet
```

```bash
python -m mmctr.data.datasets.ebnerd --prepare \
  --raw-dir data/raw/ebnerd --output-dir data/processed/ebnerd \
  --config-output .tmp/ebnerd-catalog.yaml
```

## Data Paths

Paths and feature selections are in `configs/datasets/catalog.yaml`; each processed directory needs its `manifest.json` and arrays.

| Option | Usage |
|---|---|
| `MMCTR_<DATASET>_DATA_DIR` | Override a processed data directory; use an uppercase dataset name. |
| `--dataset-config` | Select a custom catalog for training, tuning or analysis. |

```bash
export MMCTR_TIKTOK_DATA_DIR=data/processed/tiktok
python -m mmctr.cli train --dataset-name ebnerd --model-name dnn \
  --dataset-config .tmp/ebnerd-catalog.yaml
```
