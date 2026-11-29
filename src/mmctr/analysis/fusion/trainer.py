"""Prefer native module replacement; label explicit backbone adaptations where necessary."""

from dataclasses import replace
from typing import Any, Dict
import torch
from mmctr.core import ContractError
from mmctr.models.common.components.fusion import FusionOutput
from mmctr.training.optimizers import build_optimizer
from .operators import LOCAL_FUSIONS, build_diagnostic_fusion

# These boundaries preserve the production model's encoders, history and head widths.
NATIVE_SITES = {
    "dnn_mm": ("target_fusion", "history_fusion"),
    "dnn_mm_seq": ("target_fusion", "history_fusion"),
    "lmf": ("target_fusion", "history_fusion"),
    "mtfn": ("target_fusion", "history_fusion"),
    "make": ("modal_fusion",),
    "naml": ("modal_fusion",),
    "marn": ("private_fusion",),
    "em3": ("fq_former",),
    "diff_msin": ("src_fusion",),
    "m3srec": ("target_fusion", "history_fusion"),
    "mb": ("fusion",),
}


class FusionReplacement(torch.nn.Module):
    """Keep a native fusion site's calling convention and output width.

    Local operators act token-wise for sequence input. Standard linear output
    adapters preserve downstream layers. Auxiliary losses are collected by the
    enclosing model wrapper, including for native callers that ignore them.
    """

    def __init__(self, method, names, dimension, output_dim, config, interface="mapping"):
        super().__init__()
        self.names, self.interface = tuple(names), interface
        self.operator = build_diagnostic_fusion(method, dimension, names, config)
        self.output_dim = output_dim
        self.adapter = (
            torch.nn.Identity()
            if self.operator.output_dim == output_dim
            else torch.nn.Linear(self.operator.output_dim, output_dim)
        )
        self.losses = []

    def forward(self, features, presence=None):
        if self.interface == "tokens":
            features = {name: features[:, i] for i, name in enumerate(self.names)}
        elif self.interface == "tuple":
            features = dict(zip(self.names, features))
        shape = features[self.names[0]].shape
        values = {n: features[n] for n in self.names}
        if presence is not None:
            values = {n: v * presence[n].unsqueeze(-1) for n, v in values.items()}
        flat = {n: v.reshape(-1, v.shape[-1]) for n, v in values.items()}
        result = self.operator(flat)
        fused = self.adapter(result.fused).reshape(*shape[:-1], self.output_dim)
        if self.training:
            self.losses.append(dict(result.auxiliary_losses))
        if self.interface in ("tokens", "tensor_mapping"):
            return fused
        if self.interface == "tuple":
            # Only reporting consumes these weights; no native computation uses them.
            weights = fused.new_full((shape[0], len(self.names)), 1 / len(self.names))
            return fused, weights
        return FusionOutput(fused)

    def forward_with_attention(self, features, presence=None):
        result = self(features, presence)
        shape = result.fused.shape[:-1] + (len(self.names),)
        # NAML exposes these as representations only. The replacement has no
        # common notion of attention, so zeros explicitly mean unavailable.
        return result, result.fused.new_zeros(shape)


class FusionModel(torch.nn.Module):
    def __init__(self, backbone, sites):
        super().__init__()
        self.backbone = backbone
        self.sites = sites

    def forward(self, batch):
        for site in self.sites:
            getattr(self.backbone, site).losses.clear()
        output = self.backbone(batch)
        losses = dict(output.auxiliary_losses)
        for site in self.sites:
            layer = getattr(self.backbone, site)
            for i, terms in enumerate(layer.losses):
                for key, value in terms.items():
                    losses["fusion_{}_{}_{}".format(site, i, key)] = value
            layer.losses.clear()
        return replace(output, auxiliary_losses=losses)


def attach(trainer, setting):
    model, name, method = trainer.model, trainer.model_name, setting["method"]
    if not hasattr(model, "feature_names") or len(model.feature_names) < 2:
        raise ContractError("fusion analysis requires a multimodal model")
    detail: Dict[str, Any]
    operator_config = setting.get("operator_config", {})
    if method in LOCAL_FUSIONS and name in NATIVE_SITES:
        sites = NATIVE_SITES[name]
        for site in sites:
            old = getattr(model, site)
            names = (
                model.history_feature_names
                if site == "history_fusion" and hasattr(model, "history_feature_names")
                else model.feature_names
            )
            interface = "mapping"
            width = getattr(old, "output_dim", model.projection_dim)
            dimension = model.projection_dim
            if name in ("em3", "m3srec"):
                interface = "tokens"
                names = getattr(model, "modal_names", names)
            elif name == "mb":
                interface, names = "tuple", model.modal_names
            elif name == "diff_msin":
                interface = "tensor_mapping"
                dimension = model.projection_dim
                width = dimension
            layer = FusionReplacement(method, names, dimension, width, operator_config, interface)
            setattr(model, site, layer)
        result = FusionModel(model, sites)
        detail = {
            "structure_policy": "native_module_replacement",
            "sites": list(sites),
            "pure_fusion_ablation": True,
            "downstream_dimensions": "unchanged via linear adapters",
            "attention_diagnostics": "unavailable for substituted NAML/MB fusion",
        }
    else:
        from .adapters import build_fusion_study_model

        # Explicit adapted experiments reuse native components; they are not
        # advertised as pure fusion ablations of the current production backbone.
        config = {**trainer.model_config, **operator_config}
        if name in ("dnn_mm", "dnn_mm_seq"):
            from .adapters import AdaptedFusionWrapper

            result = AdaptedFusionWrapper(
                "lmf", method, config, trainer.data_config[trainer.dataset_name]
            )
        else:
            result = build_fusion_study_model(
                name,
                method,
                config,
                trainer.data_config[trainer.dataset_name],
                trainer.train_config["quantization_artifact_dir"],
            )
        detail = {
            "structure_policy": getattr(result, "structure_policy", "adapted_backbone"),
            "pure_fusion_ablation": False,
            "description": "Model-specific analysis adaptation; see fusion/README.md.",
            "native_training_phases_preserved": False,
        }
        trainer.engine.alternating_phases = ()
    result.to(trainer.engine.device)
    trainer.model = trainer.engine.model = result
    trainer.engine.optimizer = build_optimizer(
        result,
        trainer.train_config["optim"],
        trainer.train_config["lr"],
        trainer.train_config["l2"],
    )
    trainer.run_context.update_metadata({"fusion_adaptation": detail})
    return detail
