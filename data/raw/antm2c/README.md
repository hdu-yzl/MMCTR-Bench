# AntM2C Inputs

Obtain AntM2C from the [ATEC provider](https://www.atecup.cn/OfficalDataSet) and retain its terms and source hashes locally.
Use this layout for raw events, images and optional local encoders:

```text
data/raw/antm2c/
├── events/
│   ├── antm2c_10m_part0
│   ├── antm2c_10m_part1
│   └── antm2c_10m_part2
├── images/AntM2C_image.tar.gz
├── encoders/
│   ├── bert/
│   └── chinese-clip/
└── tfrecords/  # Split TFRecords, text_feature.npy and image_feature.npy
```

## Prepare Training Arrays

The converter reads 28 split TFRecords and shared item arrays from `tfrecords/`.
After [environment setup](../../../README.md#requirements), run:

```bash
"$MMCTR_PYTHON" -m mmctr.data.datasets.antm2c.canonical \
  --source-dir data/raw/antm2c/tfrecords \
  --output-dir data/processed/antm2c/canonical-v1
```

## Raw Events and Encoders

Raw-event/history processing is in `mmctr.data.datasets.antm2c.raw`; batched extraction is in `mmctr.data.datasets.antm2c.encoders`, whose image adapter streams archive members without unpacking the full archive.
Install `.[multimodal]` for encoder dependencies and write regenerated features to a separate output directory.
