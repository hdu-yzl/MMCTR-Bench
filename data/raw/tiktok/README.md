# TikTok Inputs

Obtain the split files and extracted features through [HKUDS/MMSSL](https://github.com/HKUDS/MMSSL), following the provider's terms.
Place them here:

```text
data/raw/tiktok/
├── train.json
├── val.json
├── test.json
├── text_feat.npy
├── image_feat.npy
└── audio_feat.npy
```

The converter uses these embeddings directly and builds history prefixes in source list order, without reliable timestamps.
See [TikTok preprocessing](../../../docs/data.md#tiktok-canonical-v1) for the command and negative-sampling rules.
