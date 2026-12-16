"""Build and profile lightweight classifiers from serializable model specs."""
from __future__ import annotations

import warnings

import torch
import torch.nn as nn

try:
    import timm
except ImportError as exc:
    timm = None
    _TIMM_IMPORT_ERROR = exc

from model_spec import ModelSpec
from search_space import Genotype


class _UnknownTorchvisionBackbone(Exception):
    """Raised only for the fall-through-to-timm sentinel, never for internal errors."""


def _torchvision_model(name: str, dropout: float, num_classes: int, pretrained: bool) -> nn.Module:
    import torchvision.models as tvm

    if name == "shufflenet_v2_x0_5":
        weights = tvm.ShuffleNet_V2_X0_5_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.shufflenet_v2_x0_5(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
        return model
    if name == "shufflenet_v2_x1_0":
        weights = tvm.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.shufflenet_v2_x1_0(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
        return model
    if name == "resnet18":
        weights = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.resnet18(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
        return model
    if name == "mobilenet_v2":
        weights = tvm.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = tvm.mobilenet_v2(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
        return model
    raise _UnknownTorchvisionBackbone(name)


def build_from_spec(spec: ModelSpec, num_classes: int, pretrained: bool = True) -> nn.Module:
    try:
        return _torchvision_model(spec.backbone, spec.dropout, num_classes, pretrained)
    except _UnknownTorchvisionBackbone:
        pass
    if timm is None:
        raise ImportError(f"timm is required for {spec.backbone}: {_TIMM_IMPORT_ERROR}")
    if pretrained and not timm.models.is_model_pretrained(spec.backbone):
        warnings.warn(
            f"No pretrained weights exist for {spec.backbone}; falling back to random init.",
            stacklevel=2,
        )
        pretrained = False
    return timm.create_model(
        spec.backbone,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=spec.dropout,
    )


def build_model(genotype: Genotype, num_classes: int, pretrained: bool = True) -> nn.Module:
    return build_from_spec(ModelSpec.from_genotype(genotype), num_classes, pretrained)


def count_params_millions(model: nn.Module) -> float:
    return float(sum(parameter.numel() for parameter in model.parameters()) / 1e6)


def count_flops_millions(model: nn.Module, resolution: int) -> float:
    try:
        from thop import profile
    except ImportError as exc:
        raise ImportError("Install thop to count FLOPs") from exc
    device = next(model.parameters()).device
    dummy = torch.randn(1, 3, resolution, resolution, device=device)
    training = model.training
    model.eval()
    macs, _ = profile(model, inputs=(dummy,), verbose=False)
    for module in model.modules():
        for name in ("total_ops", "total_params"):
            if hasattr(module, name):
                try:
                    delattr(module, name)
                except Exception:
                    pass
            if hasattr(module, "_buffers"):
                module._buffers.pop(name, None)
    model.train(training)
    return float(2.0 * macs / 1e6)
