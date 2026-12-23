"""Picks which dataset a plain-English question is about (Reports "Auto" mode)."""

from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "and", "for", "are", "what", "which", "how", "many", "much", "show", "list",
         "with", "from", "that", "this", "have", "has", "per", "all", "any", "give", "tell",
         "top", "most", "more", "less", "than", "total", "average", "number", "count"}


def _words(text: str) -> set[str]:
    # trailing "s" dropped so "orders" matches an "order_id" column
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in _WORD.findall(text.lower()) if len(w) > 2 and w not in _STOP}


def pick_dataset(question: str, entries: list[dict]) -> dict | None:
    """The ready dataset whose name/column names share the most words with the
    question. Returns None when nothing matches or the top two tie, so the
    caller can ask the user instead of guessing.

    shortcut: matches on names only, not cell values; upgrade to an LLM or
    embedding pick if users ask about values ("who is Asha?").
    """
    q = _words(question)
    scored = []
    for e in entries:
        if e.get("gold_status") != "ready":
            continue
        vocab = _words(" ".join([e.get("original_name") or "", *(e.get("columns") or [])]))
        scored.append((len(q & vocab), e))
    scored.sort(key=lambda s: s[0], reverse=True)
    if not scored or scored[0][0] == 0 or (len(scored) > 1 and scored[0][0] == scored[1][0]):
        return None
    return scored[0][1]
