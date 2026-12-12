"""Typed records for AgentRisk examples."""

from __future__ import annotations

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
