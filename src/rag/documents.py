from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def select_valid_documents(documents: Sequence[dict[str, Any]], indices: Sequence[int]) -> list[dict[str, Any]]:
    """Map FAISS results to documents while rejecting padding and duplicate ids."""
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_index in indices:
        index = int(raw_index)
        if not 0 <= index < len(documents):
            continue
        document = documents[index]
        stable_id = str(document.get("id", index))
        if stable_id not in seen:
            selected.append(document)
            seen.add(stable_id)
    return selected
