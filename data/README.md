# Data Preparation

Put inputs in `data/raw/<dataset>/`; processed data goes to `data/processed/<dataset>/`.
Run these commands from the repository root after [environment setup](../README.md#requirements).

## AntM2C

Source: [ATEC](https://www.atecup.cn/OfficalDataSet).
The converter requires prepared train/validation/test TFRecords and shared feature arrays:

```text
data/raw/antm2c/tfrecords/
├── train*.tfrecord
├── val*.tfrecord
├── test*.tfrecord
├── text_feature.npy
└── image_feature.npy
```

```bash
"$MMCTR_PYTHON" -m mmctr.data.datasets.antm2c.canonical \
  --source-dir data/raw/antm2c/tfrecords --output-dir data/processed/antm2c
```

Allow about 161 GiB for the processed output.

## MicroLens

Source: [MicroLens](https://github.com/westlake-repl/MicroLens).
Place `train.parquet` and `item_feature.parquet` in `data/raw/microlens/`.

```bash
"$MMCTR_PYTHON" - <<'PY'
from pathlib import Path
from mmctr.data.datasets.microlens.preprocessing import prepare_microlens

prepare_microlens(Path("data/raw/microlens"), Path("data/processed/microlens"))
PY
```

## TikTok

Source: [HKUDS/MMSSL](https://github.com/HKUDS/MMSSL).
Place `train.json`, `val.json`, `test.json`, `text_feat.npy`, `image_feat.npy`
and `audio_feat.npy` in `data/raw/tiktok/`.

```bash
"$MMCTR_PYTHON" - <<'PY'
from pathlib import Path
from mmctr.data.datasets.tiktok.preprocessing import prepare_tiktok

prepare_tiktok(Path("data/raw/tiktok"), Path("data/processed/tiktok"))
PY
```

## EB-NeRD

Download the small dataset and embedding archives from [EB-NeRD](https://recsys.eb.dk/dataset/).
Extract the seven Parquet files into this layout:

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
"$MMCTR_PYTHON" -m mmctr.data.datasets.ebnerd --prepare \
  --raw-dir data/raw/ebnerd --output-dir data/processed/ebnerd \
  --config-output .tmp/ebnerd-catalog.yaml
```

## Data Paths

Dataset paths and feature selections are in `configs/datasets/catalog.yaml`.
For data stored elsewhere, set its processed directory:

```bash
export MMCTR_TIKTOK_DATA_DIR=/absolute/path/to/tiktok
```

Use `--dataset-config <catalog.yaml>` for a custom catalog. Each processed directory
must contain its `manifest.json` and data arrays.
