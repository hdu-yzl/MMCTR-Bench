"""Candidate-side representation interface; native encoders and frozen quantizers stay intact."""

from typing import Mapping
import torch
from mmctr.core import Batch, ContractError
from mmctr.models.mm_models.psrq import MCCA
from mmctr.models.mm_models.qarm import QARM


def alignment_features(model: torch.nn.Module, batch: Batch) -> Mapping[str, torch.Tensor]:
    """Extract the same candidate-side interface across ordinary and quantized models."""
    if isinstance(model, QARM):
        return model._project_quantized_target(batch)
    if isinstance(model, MCCA):
        raw = model._raw_target(batch)
        codes, _ = model.quantizer.encode_items(raw)
        encoded = {"id": model.embedding(batch.item_features["id"]).squeeze(1)}
        presence = {}
        for name in model.quantized_modalities:
            present = model._present(raw[name])
            encoded[name] = model._embed_codes(name, codes[name]) * present.unsqueeze(-1)
            presence[name] = present
        return model.projectors(encoded, presence)
    if hasattr(model, "project_target"):
        return model.project_target(batch)
    raise ContractError("alignment requires a multimodal model with an encoded content interface")


class AlignmentFeatures(torch.nn.Module):
    """DMF-only auxiliary projections never enter its CTR similarity or prediction paths."""

    def __init__(self, model, data_config):
        super().__init__()
        self.projections = torch.nn.ModuleDict()
        if getattr(model, "similarity_source", None) == "frozen_features":
            for name in model.non_id_features:
                self.projections[name] = torch.nn.Linear(
                    int(data_config["mm_dims"][name]), model.projection_dim, bias=False
                )

    def forward(self, model, batch):
        features = dict(alignment_features(model, batch))
        for name, projection in self.projections.items():
            features[name] = projection(features[name])
        return features
