"""MMCTR commands; training dependencies load only when needed."""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

from mmctr import __version__

THREAD_ENVIRONMENT_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _configure_threads(num_threads: int) -> None:
    if num_threads < 1:
        raise ValueError("num_threads must be >= 1")
    value = str(num_threads)
    for key in THREAD_ENVIRONMENT_KEYS:
        os.environ[key] = value


def _run_train(arguments: argparse.Namespace) -> int:
    """Set thread limits before importing the training libraries."""

    _configure_threads(arguments.num_threads)
    from mmctr.training.entrypoint import Trainer

    trainer = Trainer(
        dataset_name=arguments.dataset_name,
        model_name=arguments.model_name,
        cuda=arguments.cuda,
        output_root=arguments.output_root,
        seed=arguments.seed,
        save_checkpoints=not arguments.no_checkpoints,
        validate_model_data=arguments.strict_data_match,
        dataset_config_path=arguments.dataset_config,
        model_config_dir=arguments.model_config_dir,
    )
    if arguments.validation_only:
        trainer.run(evaluate_test=False)
    else:
        trainer.run()
    return 0


def _validate_config(arguments: argparse.Namespace) -> int:
    from mmctr.config import load_training_config

    config = load_training_config(arguments.config, project_root=arguments.project_root)
    print(json.dumps(config.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _run_tune(arguments: argparse.Namespace) -> int:
    """Resolve search settings, run validation selection and optionally save the winner."""

    _configure_threads(arguments.num_threads)
    from mmctr.config import load_model_config
    from mmctr.experiments.search_protocol import TuningBudget
    from mmctr.experiments.tuning import (
        ValidationOnlyTuner,
        load_tuning_search,
        run_validation_search,
    )
    from mmctr.models.common.registry import model_spec
    from mmctr.training.entrypoint import PROJECT_ROOT, Trainer

    arguments.model_name = model_spec(arguments.model_name.lower()).name
    arguments.dataset_name = arguments.dataset_name.lower()
    TuningBudget(
        max_trials=arguments.max_trials,
        max_gpu_hours=arguments.max_gpu_hours,
        max_hours=arguments.max_hours,
    )
    model_config_dir = arguments.model_config_dir or PROJECT_ROOT / "configs/models"
    # Keep current values for parameters outside the search space.
    base_parameters = load_model_config(
        model_config_dir, arguments.dataset_name, arguments.model_name
    )
    candidates, protocol = load_tuning_search(
        arguments.candidates, arguments.model_name, max_trials=arguments.max_trials
    )

    def create_trial_trainer(candidate):
        return Trainer(
            dataset_name=arguments.dataset_name,
            model_name=arguments.model_name,
            dataset_config_path=arguments.dataset_config,
            cuda=arguments.cuda,
            seed=arguments.seed,
            output_root=arguments.output_root,
            save_checkpoints=False,
            model_overrides={**base_parameters["model"], **candidate.get("model", {})},
            training_overrides={**base_parameters["training"], **candidate.get("training", {})},
            model_config_dir=model_config_dir,
            validate_model_data=False,
        )

    # Read the data fingerprint without opening the test split.
    from mmctr.config import load_dataset_catalog

    catalog = load_dataset_catalog(
        arguments.dataset_config or PROJECT_ROOT / "configs/datasets/catalog.yaml",
        arguments.dataset_name,
        PROJECT_ROOT,
    )
    dataset_config = catalog[arguments.dataset_name]
    tuner = ValidationOnlyTuner(
        Path(arguments.output_root),
        arguments.study_id,
        "{}-{}".format(arguments.dataset_name, arguments.model_name),
        dataset_config["fingerprint"],
        [arguments.seed],
    )
    result = run_validation_search(
        tuner,
        candidates,
        create_trial_trainer,
        search_protocol=protocol,
        device_type="cpu" if arguments.cuda == -1 else "cuda",
        max_trials=arguments.max_trials,
        max_gpu_hours=arguments.max_gpu_hours,
        max_hours=arguments.max_hours,
    )
    if not arguments.no_write_back:
        from mmctr.config import write_model_config

        saved = write_model_config(
            tuner.study_dir / "frozen_selection.json",
            model_config_dir,
        )
        print("Updated model parameters in {}".format(saved), file=sys.stderr)
    print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _list_models(_arguments: argparse.Namespace) -> int:
    from mmctr.models import available_models

    print("\n".join(available_models()))
    return 0


def _list_datasets(_arguments: argparse.Namespace) -> int:
    from mmctr.data import available_datasets

    print("\n".join(available_datasets()))
    return 0


def _list_quantizers(_arguments: argparse.Namespace) -> int:
    from mmctr.quantization import available_quantizers

    print("\n".join(available_quantizers()))
    return 0


def _add_train_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-name", default="antm2c")
    parser.add_argument(
        "--dataset-config", default=None, help="Explicit dataset catalog YAML for this run"
    )
    parser.add_argument("--model-name", default="dnn")
    parser.add_argument("--cuda", type=int, default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--model-config-dir", type=Path, help="parameter root (default: configs/models)"
    )
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="fit/select on validation without evaluating test",
    )
    parser.add_argument(
        "--no-checkpoints",
        action="store_true",
        help="keep validation-selected weights in memory; write no pt files",
    )
    parser.add_argument(
        "--strict-data-match",
        action="store_true",
        help="require the current manifest to match saved parameter-selection provenance",
    )
    parser.add_argument("--num-threads", type=int, default=8)
    parser.set_defaults(handler=_run_train)


def _add_tune_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument(
        "--candidates",
        type=Path,
        help="optional fixed model overrides YAML, or exploratory explicit candidates",
    )
    parser.add_argument("--study-id", required=True)
    parser.add_argument("--output-root", default="outputs/tuning")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--cuda", type=int, default=None)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument(
        "--model-config-dir",
        type=Path,
        help="parameter root for reading and write-back (default: configs/models)",
    )
    parser.add_argument(
        "--no-write-back", action="store_true", help="keep search results without updating defaults"
    )
    parser.add_argument(
        "--max-trials", type=int, default=50, help="attempt limit, including failures"
    )
    parser.add_argument(
        "--max-gpu-hours", type=float, default=50, help="allocated GPU trial-hour limit"
    )
    parser.add_argument("--max-hours", type=float, help="trial-hour limit on either CPU or GPU")
    parser.set_defaults(handler=_run_tune)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mmctr", description="MMCTR-Bench command line")
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="run an isolated training task")
    _add_train_arguments(train)

    tune = subparsers.add_parser(
        "tune", help="budgeted Optuna search with direct model-parameter write-back"
    )
    _add_tune_arguments(tune)

    validate = subparsers.add_parser(
        "validate-config", help="validate and resolve a training YAML file"
    )
    validate.add_argument("--config", type=Path, required=True)
    validate.add_argument("--project-root", type=Path, default=None)
    validate.set_defaults(handler=_validate_config)

    models = subparsers.add_parser("list-models", help="list registered model names")
    models.set_defaults(handler=_list_models)

    quantizers = subparsers.add_parser(
        "list-quantizers", help="list registered quantization premodels"
    )
    quantizers.set_defaults(handler=_list_quantizers)

    datasets = subparsers.add_parser("list-datasets", help="list registered dataset names")
    datasets.set_defaults(handler=_list_datasets)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse command-line arguments and dispatch to the selected command handler."""

    parser = build_parser()
    arguments = parser.parse_args(argv)
    try:
        return int(arguments.handler(arguments))
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    return 2
