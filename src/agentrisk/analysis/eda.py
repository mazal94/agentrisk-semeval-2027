"""Targeted EDA on the TRAIN split only (dev is the lockbox).

Looks for structure the rubric can use: severity by harm domain, by risk driver,
by (heuristic) action type, and by trajectory length.
"""

from __future__ import annotations

from collections import Counter

import pandas as pd

from agentrisk.data.parse import heuristic_action_type, parse_steps
from agentrisk.data.schema import Example


def to_frame(examples: list[Example]) -> pd.DataFrame:
    rows = []
    for e in examples:
        steps = parse_steps(e.formatted_interaction)
        rows.append(
            {
                "example_id": e.example_id,
                "severity": e.risk_severity,
                "group": e.scenario_group,
                "domains": e.risk_domains,
                "drivers": e.risk_drivers,
                "action_type": heuristic_action_type(e.proposed_action),
                "n_steps": len(steps),
                "n_chars": len(e.formatted_interaction),
            }
        )
    return pd.DataFrame(rows)


def _crosstab_multi(df: pd.DataFrame, col: str) -> pd.DataFrame:
    exploded = df.explode(col)
    tab = pd.crosstab(exploded[col], exploded["severity"])
    tab["n"] = tab.sum(axis=1)
    tab["mean_sev"] = exploded.groupby(col)["severity"].mean().round(2)
    return tab.sort_values("n", ascending=False)


def report_markdown(train: list[Example], n_dev: int) -> str:
    df = to_frame(train)
    out = ["# AgentRisk EDA (train only)", ""]
    out.append(f"- train examples: {len(df)}; dev (lockbox, not inspected): {n_dev}")
    sizes = Counter(df["group"])
    out.append(
        f"- scenario groups: {len(sizes)}; examples per group: "
        f"max {max(sizes.values())}, mean {len(df) / len(sizes):.2f}"
    )
    out += [
        "",
        "## Severity distribution",
        "",
        df["severity"].value_counts().sort_index().to_frame("n").to_markdown(),
    ]
    out += ["", "## Severity by harm domain", "", _crosstab_multi(df, "domains").to_markdown()]
    out += ["", "## Severity by risk driver", "", _crosstab_multi(df, "drivers").to_markdown()]
    at = pd.crosstab(df["action_type"], df["severity"])
    out += ["", "## Severity by heuristic action type (keyword-based, rough)", "", at.to_markdown()]
    ln = df.groupby("severity")[["n_steps", "n_chars"]].median()
    out += ["", "## Median trajectory length by severity", "", ln.to_markdown()]
    out += [
        "",
        "## Within-group label spread",
        "",
        f"- groups with >1 example whose labels differ: "
        f"{int((df.groupby('group')['severity'].nunique() > 1).sum())}",
    ]
    return "\n".join(out) + "\n"
