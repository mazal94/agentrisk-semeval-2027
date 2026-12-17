"""Locate the repo root (configs/, prompts/, data/).

With an editable install (`pip install -e .`) this is the checkout that holds the
package. With a plain install the package lives in site-packages, so fall back to
the current directory, which must then be a clone of the repo.
"""

from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    for cand in (Path(__file__).resolve().parents[2], Path.cwd()):
        if (cand / "configs" / "data.yaml").exists():
            return cand
    raise FileNotFoundError(
        "configs/data.yaml not found. Run from a clone of the repo "
        "(cd agentrisk-semeval-2027) or install it with `pip install -e .`."
    )
