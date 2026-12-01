"""Shared single-model execution; experiments own their intervention, not a training loop."""

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from typing import Any, Dict

from mmctr.core import ContractError
from .comparison import compare_auc

DATASETS = ("antm2c", "microlens", "tiktok", "ebnerd")
ALIGNMENT_WEIGHTS = (0.001, 0.005, 0.01, 0.05, 0.1)
MASK_RATES = (0.1, 0.3, 0.5, 0.7)


def _nonnegative_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be finite and >= 0")
    return number


def _learning_rate(value: str) -> float:
    number = _nonnegative_float(value)
    if number == 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return number


def _dropout(value: str) -> float:
    number = _nonnegative_float(value)
    if number >= 1:
        raise argparse.ArgumentTypeError("must be < 1")
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def parser_for(description: str, *, datasets=DATASETS) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", "--model-name", dest="model", required=True, type=str.lower)
    parser.add_argument(
        "--dataset", "--dataset-name", dest="dataset", choices=datasets, default="antm2c"
    )
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--cuda", type=int, default=0, help="GPU index; -1 selects CPU")
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--dataset-config", help="optional dataset catalog YAML")
    parser.add_argument(
        "--config", type=Path, help="fixed overrides YAML with model and/or training mappings"
    )
    parser.add_argument(
        "--model-config-dir", type=Path, help="parameter root (default: configs/models)"
    )
    parameters = parser.add_argument_group(
        "parameter overrides", "Override --config and model YAML"
    )
    parameters.add_argument("--lr", type=_learning_rate, help="learning rate")
    parameters.add_argument("--l2", type=_nonnegative_float, help="optimizer weight decay")
    parameters.add_argument("--dropout", type=_dropout, help="CTR model dropout probability")
    parameters.add_argument("--batch-size", type=_positive_int, help="examples per batch")
    parameters.add_argument("--max-epochs", type=_positive_int, help="maximum training epochs")
    parameters.add_argument(
        "--early-stop-patience", type=_positive_int, help="epochs without validation improvement"
    )
    parser.add_argument("--output-root", type=Path, default=Path("outputs/analysis"))
    parser.add_argument("--run-id", help="optional unique experiment directory name")
    return parser


def _overrides(args: argparse.Namespace) -> Dict[str, Any]:
    from mmctr.config import load_yaml_mapping

    data = load_yaml_mapping(args.config) if args.config else {}
    if set(data) - {"model", "training"} or any(not isinstance(v, dict) for v in data.values()):
        raise ContractError("analysis --config accepts only model/training mappings")
    for key in ("lr", "l2", "batch_size", "max_epochs", "early_stop_patience"):
        value = getattr(args, key, None)
        if value is not None:
            data.setdefault("training", {})[key] = value
    if args.dropout is not None:
        data.setdefault("model", {})["dropout"] = args.dropout
    return data


def _write(path, payload):
    from mmctr.utils.run_context import _atomic_write_text

    _atomic_write_text(path, json.dumps(payload, indent=2, allow_nan=False))


def execute(args, family, settings, attach=None, final_evaluator=None, *, paired=True):
    """Train each experiment arm and evaluate validation-selected weights on test."""
    from mmctr.models.common.registry import model_spec

    model_name = model_spec(args.model).name
    overrides = _overrides(args)
    if not settings:
        raise ContractError("analysis requires at least one setting")
    protocol = {
        "version": "paper-analysis-v1",
        "family": family,
        "model": model_name,
        "dataset": args.dataset,
        "seed": args.seed,
        "settings": settings,
        "fixed_overrides": overrides,
        "model_config_dir": str(args.model_config_dir)
        if args.model_config_dir
        else "configs/models",
        "selection": "validation_auc",
        "native_control": paired,
        "search": "alignment_weight_only" if family == "alignment" else "fixed_configuration",
    }
    from mmctr.cli.app import _configure_threads

    _configure_threads(args.num_threads)
    from mmctr.config import load_dataset_catalog
    from mmctr.experiments.tuning import ValidationOnlyTuner, run_validation_search
    from mmctr.training import entrypoint
    from mmctr.training.entrypoint import Trainer
    from mmctr.utils.helper import setup_seed

    catalog = load_dataset_catalog(
        args.dataset_config or entrypoint.PROJECT_ROOT / "configs/datasets/catalog.yaml",
        args.dataset,
        entrypoint.PROJECT_ROOT,
    )
    run_id = (
        args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8]
    )
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ContractError("run-id must be a single directory name")
    root = args.output_root.resolve() / family / args.dataset / model_name / run_id
    root.mkdir(parents=True, exist_ok=False)
    source_root = Path(__file__).parent
    protocol["source_hashes"] = {
        str(p.relative_to(source_root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(source_root.rglob("*.py"))
    }
    protocol["data_fingerprint"] = catalog[args.dataset]["fingerprint"]
    _write(root / "protocol.json", protocol)
    _write(root / "status.json", {"status": "running"})

    def run_arm(name, candidates, intervention, evaluator):
        arm_dir = root / name
        adaptations: Dict[str, Any] = {}

        def factory(candidate):
            trainer = Trainer(
                dataset_name=args.dataset,
                model_name=model_name,
                seed=args.seed,
                cuda=args.cuda,
                save_checkpoints=False,
                model_config_dir=args.model_config_dir,
                dataset_config_path=args.dataset_config,
                output_root=str(root),
                run_parent=arm_dir,
                model_overrides=overrides.get("model"),
                training_overrides=overrides.get("training"),
            )
            try:
                if trainer.data_config[args.dataset]["fingerprint"] != protocol["data_fingerprint"]:
                    raise ContractError("analysis data changed after the protocol was recorded")
                setup_seed(args.seed)
                detail = intervention(trainer, candidate) if intervention else {}
                adaptations.clear()
                adaptations.update(detail or {})
                trainer.run_context.write_resolved_config(
                    {
                        "model": trainer.model_config,
                        "data": trainer.data_config[args.dataset],
                        "train": trainer.train_config,
                        "analysis": {
                            **protocol,
                            "arm": name,
                            "setting": candidate,
                            "adaptation": detail,
                        },
                        "run": trainer.run_context.runtime_config(),
                    }
                )
                return trainer
            except BaseException as error:
                trainer.run_context.finalize("failed", error=repr(error))
                raise

        if len(candidates) == 1:
            import torch

            trainer = factory(candidates[0])
            try:
                fitted = trainer.run(evaluate_test=False)
                epoch = int(fitted.metrics["best_epoch"])
                selection = {
                    "setting": candidates[0],
                    "seed": args.seed,
                    "run_id": trainer.run_context.run_id,
                    "data_fingerprint": protocol["data_fingerprint"],
                    "best_epoch": epoch,
                    "validation_auc": fitted.metrics["val_auc"],
                    "validation_log_loss": fitted.metrics["val_log_loss"],
                }
                trainer.run_context.update_metadata(
                    {"status": "running", "stage": "final_test", "selection": selection}
                )
                with torch.no_grad():
                    result = (
                        evaluator(trainer, epoch) if evaluator else trainer.evaluate_final(epoch)
                    )
                trainer.run_context.finalize(
                    "completed", summary={**fitted.metrics, **result.metrics}
                )
                return {
                    "adaptation": dict(adaptations),
                    "metrics": dict(result.metrics),
                    "metadata": dict(result.metadata),
                    "run_dir": str(trainer.run_context.root_dir),
                    "selection": selection,
                }
            except BaseException as error:
                trainer.run_context.finalize("failed", error=repr(error))
                raise

        tuner = ValidationOnlyTuner(root, name, family, protocol["data_fingerprint"], [args.seed])
        result = run_validation_search(
            tuner,
            candidates,
            factory,
            final_evaluator=evaluator,
            search_protocol={"mode": protocol["search"], "settings": candidates},
            device_type="cpu" if args.cuda == -1 else "cuda",
        )
        return {
            "adaptation": dict(adaptations),
            "metrics": dict(result.metrics),
            "metadata": dict(result.metadata),
            "study_dir": str(tuner.study_dir),
            "selection": json.loads((tuner.study_dir / "frozen_selection.json").read_text()),
        }

    try:
        # Train treatment and control independently.
        treatment = run_arm("treatment", settings, attach, final_evaluator)
        baseline = run_arm("control", [{}], None, None) if paired else None
        report = {"protocol": protocol, "treatment": treatment, "control": baseline}
        rows = []
        if paired:
            comparison = compare_auc(
                treatment["metrics"]["test_auc"], baseline["metrics"]["test_auc"]
            )
            report["comparison"] = comparison
            rows.append({"setting": "selected", **treatment["metrics"], **comparison})
        else:
            for regime, value in treatment["metadata"].get("populations", {}).items():
                rows.append(
                    {
                        "setting": regime,
                        **value["population"],
                        **value["comparison"],
                        "test_log_loss": value.get("test_log_loss"),
                    }
                )
        _write(root / "result.json", report)
        if rows:
            with (root / "result.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        _write(root / "status.json", {"status": "completed"})
        print(
            json.dumps(
                {
                    "result": str(root / "result.json"),
                    "csv": str(root / "result.csv"),
                    "comparison": report.get("comparison"),
                },
                indent=2,
            )
        )
        return root
    except BaseException as error:
        _write(root / "status.json", {"status": "failed", "error": repr(error)})
        raise
