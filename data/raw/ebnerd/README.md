# EB-NeRD Inputs

Download the small bundle and embedding archives from [EB-NeRD](https://recsys.eb.dk/dataset/), following its terms.
Extract them under `data/raw/ebnerd/` with this layout:

```text
ebnerd_small/
  articles.parquet
  train/behaviors.parquet
  train/history.parquet
  validation/behaviors.parquet
  validation/history.parquet
artifacts/
  Ekstra_Bladet_image_embeddings/image_embeddings.parquet
  google_bert_base_multilingual_cased/bert_base_multilingual_cased.parquet
```

Keep original ZIPs in `archives/` and source URLs, access dates and SHA-256 hashes locally.
See [EB-NeRD preparation](../../../docs/data.md#eb-nerd) for conversion and the local test split.
