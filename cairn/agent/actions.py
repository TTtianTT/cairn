from __future__ import annotations


def align_action(
    predicted: str,
    admissible: list[str],
    *,
    threshold: int = 70,
) -> tuple[str | None, int]:
    """Match predicted action string to the nearest admissible action.

    Returns (matched_action_or_None, score_0_to_100).
    Exact match always wins with score 100.
    Falls back to rapidfuzz token-sort ratio; returns None if below threshold.
    """
    if not admissible:
        return None, 0

    predicted_stripped = predicted.strip()

    # Exact match (case-insensitive)
    for a in admissible:
        if a.strip().lower() == predicted_stripped.lower():
            return a, 100

    # Fuzzy match
    from rapidfuzz import process as rfprocess
    from rapidfuzz.fuzz import token_sort_ratio

    result = rfprocess.extractOne(
        predicted_stripped,
        admissible,
        scorer=token_sort_ratio,
        score_cutoff=threshold,
    )
    if result is None:
        return None, 0
    matched, score, _ = result
    return matched, int(score)
