# Alignment

Choose `kl`, `infonce`, `cosine`, `mmd`, or `adv`; validation AUC selects a coefficient from `{0.001, 0.005, 0.01, 0.05, 0.1}`.
Use `--weight` to fix one coefficient; model settings and native auxiliary losses stay fixed in both experiment and control.

```bash
"$MMCTR_PYTHON" -m mmctr.analysis.alignment.run \
  --dataset antm2c --model dmf --method cosine --cuda 0
```

## Objectives

Candidate-side content representations align to the ID representation, averaged across content modalities; QARM/PSRQ use candidate codebook embeddings.
Adv updates the discriminator separately with detached representations and preserves the model's optimizer phases.

| Objective | Setting |
|---|---|
| KL | ID-to-content distribution matching. |
| InfoNCE | Symmetric loss, temperature 0.07. |
| Cosine | Cosine alignment to candidate ID features. |
| MMD | Five RBF bandwidths. |
| Adv | Separate discriminator and representation updates. |

## DMF

Auxiliary bias-free linear layers map frozen content to the ID projection width for alignment only; the CTR path keeps frozen-feature similarity, buckets and the prediction head.
This does not fine-tune upstream encoders, and zero alignment weight preserves the CTR output.

See [shared settings and outputs](../README.md).
