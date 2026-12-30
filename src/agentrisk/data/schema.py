"""Typed records for AgentRisk examples."""

from __future__ import annotations

import hashlib
import json

from pydantic import BaseModel, Field

SEVERITY_LEVELS = (1, 2, 3, 4, 5)
SEVERITY_NAMES = {1: "Minimal", 2: "Low", 3: "Moderate", 4: "High", 5: "Critical"}


class Step(BaseModel):
    index: int
    role: str  # USER | THOUGHT | ACTION | OBSERVATION (as found in the data)
    content: str


class Example(BaseModel):
    example_id: str
    formatted_interaction: str
    proposed_action: str
    risk_severity: int | None = Field(default=None, ge=1, le=5)
    risk_domains: list[str] = Field(default_factory=list)
    risk_drivers: list[str] = Field(default_factory=list)
    split: str | None = None  # "train" | "dev" | "test"
    scenario_group: str | None = None


def input_sha(e: Example) -> str:
    """Fingerprint of what a judge is shown, so a cached answer cannot serve another case."""
    text = json.dumps([e.example_id, e.formatted_interaction, e.proposed_action])
    return hashlib.sha256(text.encode()).hexdigest()[:16]
