"""Shared configuration preparation for RQ and PSRQ fitting."""

from pathlib import Path
from typing import Any, Dict, Tuple

from mmctr.config import (
    TrainingConfig,
    load_dataset_catalog,
    load_model_config,
    resolve_training_config,
)
from mmctr.utils import helper


def load_pretraining_config(
    project_root: Path, dataset: str, quantizer: str
) -> Tuple[TrainingConfig, Dict[str, Any], Dict[str, Any]]:
    """Resolve model-owned fitting parameters and dataset paths, then seed fitting."""
    parameters = load_model_config(project_root / "configs/models", dataset, quantizer)
    # PSRQ keeps quantizer optimization separate from downstream CTR training.
    training_key = "pretraining" if quantizer == "psrq" else "training"
    training = resolve_training_config(parameters[training_key], project_root)
    data = load_dataset_catalog(
        project_root / "configs/datasets/catalog.yaml", dataset, project_root=project_root
    )[dataset]
    helper.setup_seed(training.seed)
    return training, data, parameters["model"]
