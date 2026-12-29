"""Fitted-model identities. The same tensor layout can require distinct inference rules."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from importlib.resources import files
from types import MappingProxyType

PRIMARY = "main-4357"
MEMBERS = ("main-4357", "main-6691", "main-8821")


@dataclass(frozen=True)
class Profile:
    name: str
    sha256: str
    transport: bool
    retention: float | None


def _profiles():
    raw = files("anviltrace").joinpath("assets").joinpath("study.json").read_bytes()
    data = json.loads(raw)
    expected = {
        f"{kind}-{seed}" for kind in ("main", "instant", "direct") for seed in (4357, 6691, 8821)
    }
    w = data["weights"]
    rates = data["instant_retention"]
    if (
        set(w) != expected
        or len(set(w.values())) != 9
        or any(not re.fullmatch("[0-9a-f]{64}", s) for s in w.values())
        or set(rates) != {k for k in w if k.startswith("instant-")}
        or any(type(r) not in (float, int) or not 0 <= r <= 1 for r in rates.values())
    ):
        raise ValueError("invalid bundled study profiles")
    return MappingProxyType(
        {k: Profile(k, v, not k.startswith("direct-"), rates.get(k)) for k, v in w.items()}
    )


PROFILES = _profiles()
BY_DIGEST = MappingProxyType({p.sha256: p for p in PROFILES.values()})
