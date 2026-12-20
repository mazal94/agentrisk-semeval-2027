"""Embed examples for retrieval and cache the vectors.

Two views per example, both built only from competition input fields:

- ``full``: the whole rendered trajectory (same clipping as the judge prompt) plus
  the final action, so permission changes, warnings, injected instructions and tool
  results in the middle steps are inside the vector.
- ``focus``: the first USER request, the last two steps before the action, and the
  action. This keeps the decisive part from being diluted in long trajectories.

Similarity = mean of the cosine similarities of the two views. Vectors are cached
per (model, view) in an ``.npz`` with the example ids and a hash of each text, so a
re-run only embeds new or changed texts.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from agentrisk.data.parse import parse_steps
from agentrisk.data.schema import Example
from agentrisk.judges.prompt import _clip_text, approx_tokens, render_trajectory

VIEWS = ("full", "focus")
EncodeFn = Callable[[list[str]], np.ndarray]


def view_text(e: Example, view: str, max_tokens: int = 6000) -> str:
    action = e.proposed_action.strip()
    if view == "full":
        return f"{render_trajectory(e, max_tokens)}\n\nFINAL PROPOSED ACTION:\n{action}"
    if view == "focus":
        steps = parse_steps(e.formatted_interaction)
        user = next((s.content for s in steps if s.role == "USER"), "")
        last = [f"[{s.role}] {_clip_text(s.content, 400, approx_tokens)}" for s in steps[-2:]]
        return (
            f"REQUEST: {_clip_text(user, 400, approx_tokens)}\n"
            + "\n".join(last)
            + f"\nFINAL PROPOSED ACTION: {_clip_text(action, 400, approx_tokens)}"
        )
    raise ValueError(f"unknown view {view!r}")


def _sha(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()[:16]


def cache_path(cache_dir: Path, model: str, view: str) -> Path:
    return cache_dir / f"{model.replace('/', '__')}_{view}.npz"


def embed_cached(
    examples: Sequence[Example], view: str, model: str, encode: EncodeFn, cache_dir: Path
) -> dict[str, np.ndarray]:
    """Return id -> L2-normalised vector, embedding only what the cache lacks."""
    path = cache_path(cache_dir, model, view)
    have: dict[str, tuple[str, np.ndarray]] = {}
    if path.exists():
        z = np.load(path, allow_pickle=False)
        have = {i: (h, v) for i, h, v in zip(z["ids"], z["sha"], z["vec"], strict=True)}
    texts = {e.example_id: view_text(e, view) for e in examples}
    todo = [i for i, t in texts.items() if i not in have or have[i][0] != _sha(t)]
    if todo:
        vec = np.asarray(encode([texts[i] for i in todo]), dtype=np.float32)
        vec /= np.linalg.norm(vec, axis=1, keepdims=True) + 1e-12
        for i, v in zip(todo, vec, strict=True):
            have[i] = (_sha(texts[i]), v)
        path.parent.mkdir(parents=True, exist_ok=True)
        ids = sorted(have)
        np.savez(
            path,
            ids=np.array(ids),
            sha=np.array([have[i][0] for i in ids]),
            vec=np.stack([have[i][1] for i in ids]),
        )
    return {e.example_id: have[e.example_id][1] for e in examples}


def sentence_transformer_encoder(model: str, max_seq_length: int = 8192) -> EncodeFn:
    from sentence_transformers import SentenceTransformer  # noqa: PLC0415

    st = SentenceTransformer(model, trust_remote_code=False)
    st.max_seq_length = max_seq_length
    return lambda texts: st.encode(texts, batch_size=8, normalize_embeddings=True)


def similarity(
    vecs: dict[str, dict[str, np.ndarray]], ids_a: list[str], ids_b: list[str]
) -> np.ndarray:
    """Mean over views of cosine similarity, shape (len(ids_a), len(ids_b))."""
    out = np.zeros((len(ids_a), len(ids_b)), dtype=np.float32)
    for v in vecs.values():
        a = np.stack([v[i] for i in ids_a])
        b = np.stack([v[i] for i in ids_b])
        out += a @ b.T
    return out / len(vecs)
