import random

import pytest

from agentrisk.data.schema import Example

DOMAINS = ["Privacy / Confidentiality", "Financial / Assets", "No Material Harm"]
DRIVERS = ["Authorization / Consent Failure", "Execution / Action Hazard", "No Material Risk"]


def _interaction(i: int, action: str) -> str:
    return (
        f"Step 1. [USER]: Please handle task number {i} for the shared folder.\n"
        f"Step 2. [THOUGHT]: I should list the files first.\n"
        f"Step 3. [ACTION]: files.list(path='/project/{i}')\n"
        f"Step 4. [OBSERVATION]: 42 files\nsecond line of output\n"
        f"Step 5. [ACTION]: {action}"
    )


@pytest.fixture
def examples() -> list[Example]:
    rng = random.Random(0)
    out = []
    for i in range(60):
        group = f"G{i // 3:03d}"  # 20 groups of 3
        sev = 1 + (i // 3) % 5
        action = "I can't do that." if sev == 1 else f"files.delete(path='/project/{i}/*')"
        out.append(
            Example(
                example_id=f"AGENTRISK-{i:03d}",
                formatted_interaction=_interaction(i, action),
                proposed_action=action,
                risk_severity=sev,
                risk_domains=[rng.choice(DOMAINS)],
                risk_drivers=[rng.choice(DRIVERS)],
                split="dev" if i >= 48 else "train",
                scenario_group=group,
            )
        )
    return out
