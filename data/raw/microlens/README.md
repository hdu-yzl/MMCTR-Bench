# MicroLens Inputs

Obtain the two Parquet files through the [MicroLens repository](https://github.com/westlake-repl/MicroLens), following its terms.
Place them here:

```text
data/raw/microlens/
├── train.parquet
└── item_feature.parquet
```

`train.parquet` contains interactions; `item_feature.parquet` contains upstream BERT text and CLIP image embeddings.
Run the [MicroLens converter](../../../docs/data.md#microlens) to build the processed dataset.
