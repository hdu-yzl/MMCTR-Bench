# MMCTR-Bench

Experiment code for **MMCTR-Bench: A Comprehensive and Diagnostic Benchmark for Multimodal Click-Through Rate Prediction**.

Kailiang Hao, Chaohua Yang, Xiongda Chen, Jintao Huang, Yonglin Wei, Dugang Liu, Xing Tang,
Xiuqiang He, Zhong Ming.

**Please cite our paper if you use this code. Thanks!** See [CITATION.cff](CITATION.cff).

## Requirements

Linux, Python 3.8 and PyTorch 1.13; dependencies are listed in [pyproject.toml](pyproject.toml).
Run the following from the repository root in the existing `bm` environment; for a fresh setup, see [environment setup](CONTRIBUTING.md#environment).

```bash
conda activate bm
export MMCTR_PYTHON="$(command -v python)"
export PIP_CACHE_DIR="$PWD/.cache/pip" TMPDIR="$PWD/.tmp"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR"
"$MMCTR_PYTHON" -m pip install -e '.[training,data,optuna]'
```

## Data Preprocessing

Download [AntM2C](https://www.atecup.cn/OfficalDataSet), [MicroLens](https://github.com/westlake-repl/MicroLens), [TikTok](https://github.com/HKUDS/MMSSL), and [EB-NeRD](https://recsys.eb.dk/dataset/) into `data/raw/<dataset>/` using the [required file layouts](data/README.md).
See [data preparation](docs/data.md) for all four datasets; for example, prepare EB-NeRD with:

```bash
"$MMCTR_PYTHON" -m mmctr.data.datasets.ebnerd --prepare \
  --raw-dir data/raw/ebnerd --output-dir data/processed/ebnerd/canonical-v4 \
  --config-output .tmp/ebnerd-catalog.yaml
```

## Usage

Train one model or all 23 models on a dataset; batch training prepares missing QARM/PSRQ quantizers automatically.
Parameters are in `configs/models/<dataset>/<model>.yaml`, and results are saved under `outputs/training/`.

```bash
bash scripts/train_model.sh --dataset tiktok --model dmf --gpu 0
bash scripts/train_all_models.sh --dataset tiktok --gpus 0,1
```

## Tuning

Set the search budget per dataset/model pair; successful tuning writes the validation-selected parameters back to the model YAML.
Use `--no-write-back` to keep the current parameters or `--dry-run` to preview commands; see [search settings](docs/benchmark-protocol.md#tuning).

```bash
bash scripts/tune.sh --datasets tiktok --models dmf,simcen \
  --max-trials 20 --max-gpu-hours 4 --cuda 0
```

## Analysis

Run alignment, fusion, cold-start (AntM2C/EB-NeRD), or missing-modality experiments for one model at a time.
Add `--dry-run` to preview settings; results are saved under `outputs/analysis/`, with options described in the [analysis guide](src/mmctr/analysis/README.md).

```bash
"$MMCTR_PYTHON" -m mmctr.analysis.alignment.run --dataset antm2c --model dmf --method cosine
"$MMCTR_PYTHON" -m mmctr.analysis.fusion.run --dataset antm2c --model make --method maf
"$MMCTR_PYTHON" -m mmctr.analysis.cold_start.run --dataset antm2c --model psrq
"$MMCTR_PYTHON" -m mmctr.analysis.robustness.run --dataset antm2c --model simcen --probability 0.3
```

## Models

The benchmark includes five ID-only baselines, 16 multimodal methods and two DNN variants; see [model descriptions and references](docs/models.md).
Use the listed names with `--model`, or `--models dmf,qarm,psrq` to train a subset.

```bash
"$MMCTR_PYTHON" -m mmctr.cli list-models
"$MMCTR_PYTHON" -m mmctr.cli list-datasets
```

<!-- MAIN_TABLE_SNAPSHOT_START -->
## Reference results

Reference results for 21 models on four datasets, reported as mean ± sample standard deviation over seeds 2025–2029 (`ddof=1`, 420 runs).
See the [evaluation protocol](docs/benchmark-protocol.md); individual runs may vary with the seed and environment.

<details>
<summary>Results on AntM2C, MicroLens, TikTok and EB-NeRD</summary>

### AntM2C

| Model | AUC ↑ (mean ± std) | LogLoss ↓ (mean ± std) |
|---|---:|---:|
| autoint | 0.876872 ± 0.001141 | 0.430796 ± 0.003057 |
| dcn | 0.877555 ± 0.000716 | 0.427266 ± 0.000812 |
| deepfm | 0.877390 ± 0.000762 | 0.426978 ± 0.001678 |
| diff_msin | 0.864590 ± 0.012512 | 0.475081 ± 0.040836 |
| din | 0.876841 ± 0.000934 | 0.429837 ± 0.002637 |
| dmf | 0.884227 ± 0.001687 | 0.418914 ± 0.004014 |
| dnn | 0.877122 ± 0.000610 | 0.427930 ± 0.001512 |
| em3 | 0.877249 ± 0.004876 | 0.441474 ± 0.012958 |
| gmmf | 0.880366 ± 0.001668 | 0.425214 ± 0.004552 |
| lmf | 0.889545 ± 0.001488 | 0.403807 ± 0.003053 |
| m3srec | 0.885317 ± 0.002248 | 0.416456 ± 0.004843 |
| make | 0.893544 ± 0.003157 | 0.399262 ± 0.005901 |
| marn | 0.846796 ± 0.030815 | 0.474980 ± 0.044725 |
| mb | 0.891174 ± 0.000940 | 0.401789 ± 0.001052 |
| mmmlp | 0.892262 ± 0.000122 | 0.406994 ± 0.003104 |
| mtfn | 0.887786 ± 0.000465 | 0.407792 ± 0.000890 |
| naml | 0.875942 ± 0.001390 | 0.431518 ± 0.003567 |
| pamd | 0.889503 ± 0.000635 | 0.404988 ± 0.001851 |
| psrq | 0.885641 ± 0.000600 | 0.413156 ± 0.001268 |
| qarm | 0.890959 ± 0.001526 | 0.407300 ± 0.004566 |
| simcen | 0.882321 ± 0.001147 | 0.421007 ± 0.003018 |

### MicroLens

| Model | AUC ↑ (mean ± std) | LogLoss ↓ (mean ± std) |
|---|---:|---:|
| autoint | 0.957427 ± 0.000175 | 0.202241 ± 0.000123 |
| dcn | 0.957632 ± 0.000145 | 0.201845 ± 0.000443 |
| deepfm | 0.958371 ± 0.000142 | 0.200462 ± 0.000382 |
| diff_msin | 0.957071 ± 0.001849 | 0.229109 ± 0.024270 |
| din | 0.957340 ± 0.000273 | 0.203440 ± 0.000341 |
| dmf | 0.957865 ± 0.000308 | 0.203602 ± 0.000848 |
| dnn | 0.957561 ± 0.000156 | 0.201857 ± 0.000479 |
| em3 | 0.968902 ± 0.007069 | 0.177373 ± 0.016146 |
| gmmf | 0.958775 ± 0.000708 | 0.201636 ± 0.001412 |
| lmf | 0.971991 ± 0.000587 | 0.169853 ± 0.001581 |
| m3srec | 0.964057 ± 0.003375 | 0.238818 ± 0.074210 |
| make | 0.973433 ± 0.000100 | 0.166115 ± 0.000449 |
| marn | 0.952199 ± 0.013224 | 0.212854 ± 0.023797 |
| mb | 0.970448 ± 0.000479 | 0.172986 ± 0.000641 |
| mmmlp | 0.970966 ± 0.001302 | 0.174439 ± 0.004818 |
| mtfn | 0.971252 ± 0.000293 | 0.171994 ± 0.000863 |
| naml | 0.972434 ± 0.000564 | 0.169860 ± 0.001692 |
| pamd | 0.973717 ± 0.000473 | 0.165708 ± 0.001379 |
| psrq | 0.963130 ± 0.000381 | 0.191107 ± 0.001113 |
| qarm | 0.968736 ± 0.000315 | 0.178645 ± 0.000708 |
| simcen | 0.957187 ± 0.001847 | 0.207295 ± 0.007351 |

### TikTok

| Model | AUC ↑ (mean ± std) | LogLoss ↓ (mean ± std) |
|---|---:|---:|
| autoint | 0.769759 ± 0.005939 | 0.469214 ± 0.015520 |
| dcn | 0.762052 ± 0.006234 | 0.494021 ± 0.038708 |
| deepfm | 0.770466 ± 0.003499 | 0.441353 ± 0.072469 |
| diff_msin | 0.753061 ± 0.012195 | 0.421233 ± 0.035093 |
| din | 0.768122 ± 0.004027 | 0.466679 ± 0.004939 |
| dmf | 0.764711 ± 0.002790 | 0.463781 ± 0.003203 |
| dnn | 0.762481 ± 0.006416 | 0.472025 ± 0.008558 |
| em3 | 0.769581 ± 0.004616 | 0.461108 ± 0.025540 |
| gmmf | 0.743747 ± 0.007753 | 0.432577 ± 0.037012 |
| lmf | 0.746793 ± 0.003495 | 0.457212 ± 0.005753 |
| m3srec | 0.762954 ± 0.002835 | 0.455193 ± 0.016295 |
| make | 0.760972 ± 0.002415 | 0.473985 ± 0.004822 |
| marn | 0.729187 ± 0.032554 | 0.442987 ± 0.033977 |
| mb | 0.766587 ± 0.002944 | 0.375061 ± 0.003088 |
| mmmlp | 0.791964 ± 0.007825 | 0.447259 ± 0.063048 |
| mtfn | 0.748527 ± 0.004596 | 0.450759 ± 0.001832 |
| naml | 0.776620 ± 0.000750 | 0.401439 ± 0.001136 |
| pamd | 0.766851 ± 0.010744 | 0.419870 ± 0.042921 |
| psrq | 0.771455 ± 0.005320 | 0.512716 ± 0.032672 |
| qarm | 0.775227 ± 0.001804 | 0.446220 ± 0.007287 |
| simcen | 0.756221 ± 0.003707 | 0.407645 ± 0.030151 |

### EB-NeRD

| Model | AUC ↑ (mean ± std) | LogLoss ↓ (mean ± std) |
|---|---:|---:|
| autoint | 0.769991 ± 0.002017 | 0.256667 ± 0.001036 |
| dcn | 0.770415 ± 0.000956 | 0.257339 ± 0.000456 |
| deepfm | 0.768070 ± 0.000971 | 0.259772 ± 0.000560 |
| diff_msin | 0.764184 ± 0.001955 | 0.264270 ± 0.002573 |
| din | 0.769162 ± 0.001312 | 0.260265 ± 0.001310 |
| dmf | 0.768385 ± 0.001389 | 0.265622 ± 0.003806 |
| dnn | 0.768546 ± 0.000994 | 0.261218 ± 0.001325 |
| em3 | 0.767380 ± 0.001923 | 0.261757 ± 0.003041 |
| gmmf | 0.766106 ± 0.003429 | 0.261111 ± 0.002891 |
| lmf | 0.763650 ± 0.001388 | 0.265818 ± 0.002480 |
| m3srec | 0.769934 ± 0.000500 | 0.261598 ± 0.000401 |
| make | 0.767937 ± 0.001755 | 0.268071 ± 0.002520 |
| marn | 0.760019 ± 0.002831 | 0.278603 ± 0.040688 |
| mb | 0.770734 ± 0.001286 | 0.256948 ± 0.002155 |
| mmmlp | 0.769615 ± 0.001338 | 0.266131 ± 0.004908 |
| mtfn | 0.712496 ± 0.001293 | 0.266070 ± 0.000822 |
| naml | 0.758331 ± 0.003007 | 0.264334 ± 0.004025 |
| pamd | 0.767653 ± 0.000939 | 0.259673 ± 0.002901 |
| psrq | 0.768982 ± 0.001615 | 0.261380 ± 0.002974 |
| qarm | 0.770242 ± 0.000760 | 0.258044 ± 0.001552 |
| simcen | 0.759884 ± 0.001956 | 0.260031 ± 0.001611 |

</details>
<!-- MAIN_TABLE_SNAPSHOT_END -->

## Diagnostic Experiments

Diagnostic experiments are being organized and are not included in the current release.

## Contact

If you have any issues or ideas, feel free to contact us (kailianghao12@gmail.com)


## License

Code and documentation use [Apache-2.0](LICENSE); datasets and checkpoints retain their providers' terms.
AI tools assisted with code development.
