# Data Preparation

After [environment setup](../README.md#requirements), arrange the downloaded
files to match the directory tree for your dataset. Rename files or folders
as needed. Run your dataset's command from the repository root to generate
the training arrays and `manifest.json` locally in `data/processed/<dataset>/`.

All four commands accept `--raw-dir`, `--output-dir` and `--seed`. Use `--help`
to see dataset-specific options.

## AntM2C

[AntM2C](https://www.atecup.cn/OfficalDataSet) contains clicks on Alipay services,
interaction context, item titles and images. For this release, we standardized
click history construction and text and image feature extraction.

Keep the image archive compressed. Missing or unreadable images receive zero vectors.
Place the three CSV files and the
[BERT](https://huggingface.co/google-bert/bert-base-multilingual-uncased)
and [Chinese-CLIP](https://huggingface.co/OFA-Sys/chinese-clip-vit-base-patch16)
checkpoints in the directories shown below. Add `--device cuda:0` to run the
encoders on a GPU.

```text
data/raw/antm2c/
├── data/
│   ├── antm2c_10m_part0
│   ├── antm2c_10m_part1
│   └── antm2c_10m_part2
├── AntM2C_image.tar.gz
├── bert/
└── clip/
```

```bash
python -m mmctr.data.datasets.antm2c
```

## MicroLens

[MicroLens](https://github.com/westlake-repl/MicroLens) pairs short-video
interactions and viewing histories with BERT text and CLIP image embeddings.
The benchmark splits the labeled interactions into 80% training, 10% validation
and 10% test data.

Place both Parquet files directly in the dataset directory.

```text
data/raw/microlens/
├── train.parquet
└── item_feature.parquet
```

```bash
python -m mmctr.data.datasets.microlens
```

## TikTok

[TikTok](https://github.com/HKUDS/MMSSL) provides short-video interaction
sequences and text, image and audio features. The benchmark keeps the supplied
training, validation and test splits when generating click prediction samples.

Place the three split files and the three feature arrays in the same directory.

```text
data/raw/tiktok/
├── train.json
├── val.json
├── test.json
├── text_feat.npy
├── image_feat.npy
└── audio_feat.npy
```

```bash
python -m mmctr.data.datasets.tiktok
```

## EB-NeRD

[EB-NeRD](https://recsys.eb.dk/dataset/) records which news articles readers
saw and clicked on the Danish news site Ekstra Bladet. The benchmark uses the
small dataset and the supplied article text and image embeddings.

Extract the small dataset into `ebnerd_small/` and the embeddings into `artifacts/`.

```text
data/raw/ebnerd/
├── ebnerd_small/
│   ├── articles.parquet
│   ├── train/
│   │   ├── behaviors.parquet
│   │   └── history.parquet
│   └── validation/
│       ├── behaviors.parquet
│       └── history.parquet
└── artifacts/
    ├── Ekstra_Bladet_image_embeddings/
    │   └── image_embeddings.parquet
    └── google_bert_base_multilingual_cased/
        └── bert_base_multilingual_cased.parquet
```

```bash
python -m mmctr.data.datasets.ebnerd
```

## Data Paths

The default paths and feature selections are in `configs/datasets/catalog.yaml`.
If you choose a custom output directory, point training to the same location.

| Option | Usage |
|---|---|
| `MMCTR_<DATASET>_DATA_DIR` | Override a processed data directory; use an uppercase dataset name. |
| `--dataset-config` | Select a custom catalog for training or analysis. |

```bash
python -m mmctr.data.datasets.tiktok --output-dir data/processed/tiktok-custom
export MMCTR_TIKTOK_DATA_DIR="$PWD/data/processed/tiktok-custom"
python -m mmctr.cli train --dataset-name tiktok --model-name dnn
```
