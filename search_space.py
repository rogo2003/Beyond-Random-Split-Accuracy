"""Discrete resource-aware model-configuration space.

This project does not claim to synthesize a novel network topology. It searches
among established lightweight backbones, image resolutions, and head-dropout
settings. The manuscript should call this *multi-objective model selection* or
*configuration search*, not neural architecture search.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable, List

import numpy as np

BACKBONE_VARIANTS = [
    ("mobilenetv3_small_050", 0.50),
    ("mobilenetv3_small_075", 0.75),
    ("mobilenetv3_small_100", 1.00),
    ("mobilenetv3_large_075", 0.75),
    ("mobilenetv3_large_100", 1.00),
    ("tf_efficientnet_lite0", 1.00),
    ("tf_efficientnet_lite1", 1.00),
    ("ghostnet_050", 0.50),
    ("ghostnet_100", 1.00),
    ("shufflenet_v2_x0_5", 0.50),
    ("shufflenet_v2_x1_0", 1.00),
]
BACKBONES = [name for name, _ in BACKBONE_VARIANTS]
WIDTH_FACTORS = dict(BACKBONE_VARIANTS)
RESOLUTIONS = [128, 160, 192, 224]
DROPOUTS = [0.0, 0.1, 0.2, 0.3]
N_VAR = 3


@dataclass(frozen=True)
class Genotype:
    backbone_idx: float
    resolution_idx: float
    dropout_idx: float

    @property
    def backbone(self) -> str:
        return BACKBONES[int(np.clip(round(self.backbone_idx), 0, len(BACKBONES) - 1))]

    @property
    def resolution(self) -> int:
        return RESOLUTIONS[int(np.clip(round(self.resolution_idx), 0, len(RESOLUTIONS) - 1))]

    @property
    def dropout(self) -> float:
        return DROPOUTS[int(np.clip(round(self.dropout_idx), 0, len(DROPOUTS) - 1))]

    @property
    def width_factor(self) -> float:
        return WIDTH_FACTORS[self.backbone]

    def to_dict(self) -> dict:
        return {
            "backbone": self.backbone,
            "width_factor": self.width_factor,
            "resolution": self.resolution,
            "dropout": self.dropout,
        }

    def genotype_id(self) -> str:
        return f"{self.backbone}_r{self.resolution}_d{self.dropout:.1f}"


def genotype_bounds():
    return (
        np.array([0.0, 0.0, 0.0]),
        np.array([len(BACKBONES) - 1, len(RESOLUTIONS) - 1, len(DROPOUTS) - 1]),
    )


def decode(x: np.ndarray) -> Genotype:
    return Genotype(float(x[0]), float(x[1]), float(x[2]))


def enumerate_genotypes() -> List[Genotype]:
    return [Genotype(b, r, d) for b, r, d in product(
        range(len(BACKBONES)), range(len(RESOLUTIONS)), range(len(DROPOUTS))
    )]
