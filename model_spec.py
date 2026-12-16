"""Serializable model configuration shared by search, training, and export."""
from __future__ import annotations

from dataclasses import dataclass

from search_space import Genotype


@dataclass(frozen=True)
class ModelSpec:
    backbone: str
    resolution: int
    dropout: float
    role: str = "searched"

    def configuration_id(self) -> str:
        """Architecture/hyperparameter identity independent of experiment role."""
        safe = self.backbone.replace("/", "-")
        # `str()`/`repr()` on a float is the shortest decimal string that
        # round-trips back to the exact same value, so distinct dropout
        # floats can never collide here (unlike a fixed `.1f`, which rounds
        # e.g. 0.05 and 0.14 to the identical "0.1" and silently merges two
        # different runs' identities). For every dropout value the search
        # space actually produces (0.0/0.1/0.2/0.3) this formats identically
        # to the previous `.1f` output, so existing run directories keep
        # matching.
        return f"{safe}_r{int(self.resolution)}_d{float(self.dropout)}"

    def model_id(self) -> str:
        """Role-specific run identity, preventing baseline/search collisions."""
        configuration = self.configuration_id()
        return configuration if self.role == "searched" else f"{self.role}__{configuration}"

    def to_dict(self) -> dict:
        return {
            "backbone": self.backbone,
            "resolution": int(self.resolution),
            "dropout": float(self.dropout),
            "role": self.role,
            "configuration_id": self.configuration_id(),
            "model_id": self.model_id(),
        }

    @classmethod
    def from_dict(cls, value: dict) -> "ModelSpec":
        return cls(
            backbone=str(value["backbone"]),
            resolution=int(value["resolution"]),
            dropout=float(value.get("dropout", 0.0)),
            role=str(value.get("role", "searched")),
        )

    @classmethod
    def from_genotype(cls, genotype: Genotype, role: str = "searched") -> "ModelSpec":
        return cls(genotype.backbone, genotype.resolution, genotype.dropout, role)
