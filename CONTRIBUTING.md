# Contributing

Keep changes focused and describe any effect on data, models or evaluation.
Use training data for fitting, validation for selection, and test only after freezing the configuration and weights.

## Environment

Use Linux and the existing `bm` environment when available.
For a fresh setup, create it from [environment.yml](environment.yml) before following the [README installation steps](README.md#requirements).

```bash
export CONDA_PKGS_DIRS="$PWD/.cache/conda-pkgs"
export PIP_CACHE_DIR="$PWD/.cache/pip" TMPDIR="$PWD/.tmp"
export HF_HOME="$PWD/.cache/huggingface" TORCH_HOME="$PWD/.cache/torch"
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR" "$HF_HOME" "$TORCH_HOME"
conda env create -n bm -f environment.yml  # Fresh setup only.
conda activate bm
export MMCTR_PYTHON="$(command -v python)"
"$MMCTR_PYTHON" -m pip install -e '.[training,data,optuna,ci,dev]'
```

## Checks

Run the checks relevant to your change from the repository root.
Tests use synthetic data and do not require a GPU.

```bash
"$MMCTR_PYTHON" -m ruff format --check .
"$MMCTR_PYTHON" -m ruff check .
"$MMCTR_PYTHON" -m mypy src/mmctr
"$MMCTR_PYTHON" -m pytest --cov=mmctr --cov-report=term-missing
```

## Packaging

Build from a clean source tree and inspect both archives before publishing.
Keep data, checkpoints, results, credentials, machine settings and private analysis files out of Git and distributions; Git ignore rules alone do not exclude package contents.

```bash
"$MMCTR_PYTHON" -m build --outdir "$TMPDIR/dist"
git diff --check
```

Contributions use [Apache-2.0](LICENSE); third-party assets retain their own terms.
