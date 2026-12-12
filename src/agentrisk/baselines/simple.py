"""Cheap baselines: majority/median class and a TF-IDF kNN label prior.

The kNN baseline is a diagnostic: if it is strong under random folds but weak
under grouped folds, labels are largely scenario-templated, and the hidden test
(new scenarios) will be harder than naive CV suggests.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from agentrisk.data.parse import first_user_request
from agentrisk.data.schema import Example


def median_baseline(train: list[Example], val: list[Example]) -> list[int]:
    m = int(np.median([e.risk_severity for e in train]))
    return [m] * len(val)


def _knn_text(e: Example) -> str:
    return f"{first_user_request(e.formatted_interaction)}\n{e.proposed_action}"


def knn_scores(train: list[Example], val: list[Example], k: int = 8) -> np.ndarray:
    """Similarity-weighted mean label of the k nearest train examples (continuous)."""
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    xt = vec.fit_transform([_knn_text(e) for e in train])
    xv = vec.transform([_knn_text(e) for e in val])
    sims = cosine_similarity(xv, xt)
    y = np.array([e.risk_severity for e in train], dtype=float)
    k = min(k, len(train))
    top = np.argsort(-sims, axis=1)[:, :k]
    w = np.take_along_axis(sims, top, axis=1) + 1e-6
    return (w * y[top]).sum(axis=1) / w.sum(axis=1)
