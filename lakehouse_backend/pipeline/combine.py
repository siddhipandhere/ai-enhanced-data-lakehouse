"""
User-driven dataset combining: stack (union) or join Gold tables into a NEW
Gold dataset.

The result is saved like any other dataset (own Gold parquet + registry
entry), so SQL Explorer, Semantic Search, Reports and the Pipeline page all
work on it with no special cases. Works across file formats and across
different column sets, because every upload is already a Gold table here.
"""

from __future__ import annotations

import uuid

import pandas as pd

import config
from medallion.gold import build_gold_table, load_gold_table
from pipeline import registry

HOW_OPTIONS = {"stack", "inner", "left", "outer"}
MAX_ROWS = 2_000_000  # shortcut: stops a many-to-many join from eating all RAM; raise if needed


def merge_frames(frames: list[tuple[str, pd.DataFrame]], how: str, key: str | None) -> pd.DataFrame:
    """
    frames: [(dataset name, Gold DataFrame), ...] in the order picked.
    how:    "stack"  -> rows appended; columns missing in a dataset become empty,
                        and `_source_dataset` records where each row came from.
            "inner" / "left" / "outer" -> joined on `key` (left = keep every row
                        of the first dataset).
    The result always gets a fresh unique `id` (the app's row key), so an old
    `id` is kept as `source_id` when it is the join column.
    """
    if how not in HOW_OPTIONS:
        raise ValueError(f"how must be one of {sorted(HOW_OPTIONS)}")
    if len(frames) < 2:
        raise ValueError("Pick at least 2 datasets to combine")

    if how == "stack":
        out = pd.concat(
            [df.drop(columns=[config.JOIN_KEY], errors="ignore").assign(_source_dataset=name)
             for name, df in frames],
            ignore_index=True, sort=False)
    else:
        if not key:
            raise ValueError("Pick the column to join on")
        join_col = "source_id" if key == config.JOIN_KEY else key
        out = None
        for i, (name, df) in enumerate(frames):
            if key not in df.columns:
                raise ValueError(f"'{name}' has no column '{key}'")
            if key == config.JOIN_KEY:
                df = df.rename(columns={config.JOIN_KEY: join_col})
            else:
                df = df.drop(columns=[config.JOIN_KEY], errors="ignore")
            if out is not None:
                # Same column name in two datasets: keep both, suffix the newcomer.
                df = df.rename(columns={c: f"{c}_{i + 1}" for c in df.columns
                                        if c != join_col and c in out.columns})
                out = out.merge(df, on=join_col, how=how)
            else:
                out = df
            if len(out) > MAX_ROWS:
                raise ValueError(
                    f"The join would create over {MAX_ROWS:,} rows - the column is probably "
                    f"not unique in the datasets. Pick a more specific column.")

    out.insert(0, config.JOIN_KEY, range(len(out)))
    return out


def combine_datasets(uploaded_by: str, table_names: list[str], how: str,
                     key: str | None = None, name: str | None = None) -> dict:
    """Combines the user's ready datasets into a new Gold dataset and registers
    it. The vector index is built afterwards (see datasets/routes.py)."""
    entries = []
    for t in dict.fromkeys(table_names):  # drop duplicates, keep order
        e = registry.get_dataset(t)
        if not e or e.get("uploaded_by") != uploaded_by:
            raise ValueError(f"Dataset '{t}' not found")
        if e.get("gold_status") != "ready":
            raise ValueError(f"'{e.get('original_name') or t}' is not ready yet")
        entries.append(e)

    labels = [e.get("original_name") or e["table_name"] for e in entries]
    out = merge_frames([(lbl, load_gold_table(e["table_name"])) for lbl, e in zip(labels, entries)],
                       how, key)

    table_name = f"combined_{uuid.uuid4().hex[:8]}"
    build_gold_table(out, table_name=table_name)
    label = (name or "").strip() or f"Combined: {' + '.join(labels)}"[:120]
    return registry.upsert_dataset(
        table_name, create=True,
        original_name=label, category="derived", uploaded_by=uploaded_by,
        bronze_status="skipped", silver_status="skipped", gold_status="ready",
        vector_status="pending", record_count=len(out), columns=list(out.columns),
        source_tables=[e["table_name"] for e in entries],
        refine_notes=[f"Created by {'stacking' if how == 'stack' else how + ' join on ' + str(key)}: "
                      + ", ".join(labels)],
    )
