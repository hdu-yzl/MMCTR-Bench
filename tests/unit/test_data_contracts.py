from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from mmctr.core import ContractError
from mmctr.data import DatasetManifest, ensure_canonical_loader


def test_native_loader_retains_audited_manifest_and_rejects_wrong_identity():
    manifest = DatasetManifest("tiktok", "memory", 3, 0, {"id": 1})
    source = SimpleNamespace(
        dataset_name="tiktok", manifest=manifest, iter_batches=lambda _: iter(())
    )
    assert ensure_canonical_loader("tiktok", source) is source
    assert source.manifest is manifest
    assert manifest.fingerprint == replace(manifest).fingerprint
    with pytest.raises(ContractError, match="identity"):
        ensure_canonical_loader("microlens", source)
    source.manifest = replace(manifest, name="microlens")
    with pytest.raises(ContractError, match="identity"):
        ensure_canonical_loader("tiktok", source)


def test_non_native_loader_fails_before_training():
    with pytest.raises(ContractError, match="iter_batches"):
        ensure_canonical_loader("tiktok", object())


def test_manifest_round_trip_uses_structure_and_checks_content_integrity(tmp_path):
    from mmctr.data.datasets.arrays import load_manifest, save_manifest

    manifest = DatasetManifest("tiktok", "named-npy", 3, 0, {"text": 8})
    path = tmp_path / "manifest.json"
    save_manifest(manifest, path)
    payload = json.loads(path.read_text())
    assert "version" not in payload
    assert "schema_version" not in payload
    assert payload["storage_format"] == "named-npy"
    assert load_manifest(path).to_dict() == manifest.to_dict()
    payload["feature_dimensions"]["text"] = 16
    path.write_text(json.dumps(payload))
    with pytest.raises(ContractError, match="fingerprint does not match"):
        load_manifest(path)
