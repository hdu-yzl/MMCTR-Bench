"""Synthetic end-to-end execution of the four separate analysis entry points."""

import importlib
import json

import pytest
import yaml

from tests.integration.test_validation_tuning_cli import isolated_project_config, prepare_fixture

__all__ = ["isolated_project_config"]


@pytest.mark.parametrize(
    "family,extra",
    [
        ("alignment", ["--method", "cosine"]),
        ("fusion", ["--method", "maf"]),
        ("robustness", ["--probability", "0.3"]),
    ],
)
def test_single_model_final_test_only_after_selection(family, extra, tmp_path, monkeypatch):
    from mmctr.training.entrypoint import Trainer

    _, catalog, _ = prepare_fixture(tmp_path)
    config = tmp_path / "fixed.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "latent_dim": 4,
                    "projection_dim": 8,
                    "mlp_dims": [8],
                    "dropout": 0.0,
                    "batch_norm": False,
                },
                "training": {"max_epochs": 1, "early_stop_patience": 1, "batch_size": 4},
            }
        )
    )
    output_root = tmp_path / "results"
    calls = []
    original = Trainer.run

    def train(self, evaluate_test=True):
        assert evaluate_test is False
        calls.append(self.model_name)
        return original(self, evaluate_test=False)

    monkeypatch.setattr(Trainer, "run", train)
    from mmctr.training.engine import TrainingEngine

    original_eval = TrainingEngine.evaluate

    def evaluate(self, loader, split, epoch=0):
        if split == "test":
            assert list(output_root.rglob("frozen_selection.json"))
        return original_eval(self, loader, split, epoch)

    monkeypatch.setattr(TrainingEngine, "evaluate", evaluate)
    module = importlib.import_module("mmctr.analysis." + family + ".run")
    assert (
        module.main(
            [
                "--model",
                "dmf" if family == "alignment" else "dnn_mm",
                "--dataset",
                "tiktok",
                "--dataset-config",
                str(catalog),
                "--config",
                str(config),
                "--cuda",
                "-1",
                "--output-root",
                str(output_root),
                *extra,
            ]
        )
        == 0
    )
    assert len(set(calls)) == 1
    assert len(calls) == (6 if family == "alignment" else 2)
    reports = list(output_root.rglob("result.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text())
    assert (reports[0].parent / "result.csv").exists()
    assert report["protocol"]["family"] == family
    assert not list(output_root.rglob("*.pt"))
    assert report["comparison"]["auc_drop"] == -report["comparison"]["auc_delta"]
    assert len(list(output_root.rglob("final_test_result.json"))) == 2


@pytest.mark.parametrize("dataset", ["tiktok", "microlens"])
def test_cold_start_cli_rejects_excluded_datasets(dataset, tmp_path):
    from mmctr.analysis.cold_start.run import main

    output = tmp_path / "results"
    with pytest.raises(SystemExit) as error:
        main(["--model", "dnn", "--dataset", dataset, "--output-root", str(output)])
    assert error.value.code == 2
    assert not output.exists()
