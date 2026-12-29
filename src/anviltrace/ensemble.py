"""Load named study fits and average complete predictive laws across seeds."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .catalog import MEMBERS, PROFILES
from .formats import CUTS, STEPS
from .predict import Prediction, Predictor, prepare


def weight_path(folder: Path, name: str) -> Path:
    """Accept the flat release or a training output tree without guessing."""
    if name not in PROFILES:
        raise ValueError("unknown study fit")
    paths = [folder / (name + ".safetensors"), folder / name / "model.safetensors"]
    found = [path for path in paths if path.is_file()]
    if len(found) != 1:
        raise ValueError(f"expected exactly one local archive for {name}")
    return found[0]


@dataclass(frozen=True)
class MixturePrediction:
    """Draw one member per path. Transition parameters stay separate."""

    members: tuple[Prediction, ...]
    name = "mixture"

    def __post_init__(self):
        if (
            tuple(m.name for m in self.members) != MEMBERS
            or len({m.input_sha256 for m in self.members}) != 1
        ):
            raise ValueError("expected the three ordered main forecasts on one history")

    @property
    def point(self) -> Tensor:
        return torch.stack([m.point for m in self.members]).mean(0)

    @property
    def cdf(self) -> Tensor:
        return torch.stack([m.cdf for m in self.members]).mean(0)

    @property
    def input_sha256(self) -> str:
        return self.members[0].input_sha256

    @property
    def member_sha256(self) -> tuple[str, ...]:
        return tuple(m.model_sha256 for m in self.members)

    def cell(self, x: int, y: int, level: int = 133, *, length: int = 3):
        """Average probabilities after solving each member's law separately."""
        rows = [m.cell(x, y, level, length=length) for m in self.members]
        n = len(rows)
        return {
            **{k: rows[0][k] for k in ("cell", "level", "length", "minutes")},
            **{k: math.fsum(r[k] for r in rows) / n for k in ("expected_hits", "none")},
            **{
                k: [math.fsum(items) / n for items in zip(*(r[k] for r in rows), strict=True)]
                for k in ("point", "by", "first", "run_by", "count")
            },
            "members": list(MEMBERS),
            "member_retention": [r["retention"] for r in rows],
        }

    def arrays(self):
        """Aggregate maps and member-specific tensors. All arrays are pickle-free."""
        return {
            "level": np.asarray(CUTS, dtype=np.uint8),
            "minutes": np.arange(5, 5 * STEPS + 1, 5, dtype=np.uint8),
            "input_sha256": np.array(self.input_sha256),
            "members": np.asarray(MEMBERS),
            "member_sha256": np.asarray(self.member_sha256),
            "point": self.point.numpy(),
            "cdf": self.cdf.numpy(),
            **{
                "member_" + key: np.stack([getattr(m, key).numpy() for m in self.members])
                for key in ("point", "keep", "offset", "weights")
            },
        }


class Mixture:
    """Equal mixture of the three main fits, evaluated sequentially."""

    name = "mixture"

    def __init__(self, folder, *, device="cpu", kernel="torch"):
        self.models = tuple(_single(Path(folder), m, device, kernel) for m in MEMBERS)

    def __call__(self, history) -> MixturePrediction:
        x = prepare(history)
        return MixturePrediction(tuple(m(x) for m in self.models))


def _single(folder, name, device, kernel):
    return Predictor(
        weights=weight_path(folder, name),
        sha256=PROFILES[name].sha256,
        device=device,
        kernel=kernel,
    )


def load_study(folder, name="mixture", *, device="cpu", kernel="torch") -> Predictor | Mixture:
    """Verify local fits and apply the corresponding study rules."""
    if name == "mixture":
        return Mixture(folder, device=device, kernel=kernel)
    return _single(Path(folder), name, device, kernel)
