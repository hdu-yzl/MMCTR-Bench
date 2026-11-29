# Robustness to missing modalities

```bash
"$MMCTR_PYTHON" -m mmctr.analysis.robustness.run \
  --dataset antm2c --model simcen --probability 0.3 --cuda 0
```

Select one rate from `{0.1, 0.3, 0.5, 0.7}`. Every invocation retrains this model at
that rate and trains its complete-modality control. This measures adaptation to a
missing-modality environment, rather than suddenly masking a model trained on clean data.

`data.py` samples a separate Bernoulli mask for each instance and non-ID modality,
on **train, validation and test**. Each selected modality's entire vector is zeroed;
the same instance mask applies to its target, history and same-named user/context
modality. IDs, structured ID fields, labels and history validity are retained. By
default all non-ID item/history modalities are eligible, including audio on TikTok.
`--modalities text image` limits the experiment explicitly.

Training masks change per epoch. Validation/test use distinct fixed random streams,
reproducible across batch sizes. `--mask-seed` defaults to 2025, independently of the
training seed. Empty/padded histories remain padded. Stored feature arrays are unchanged.

ID-only models may be selected as controls; their prediction inputs do not use the
masked content. See [shared options and outputs](../README.md).
