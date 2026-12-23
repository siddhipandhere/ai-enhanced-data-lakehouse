"""Data-quality profile of a Gold table: what's missing, duplicated or odd."""

from __future__ import annotations

import pandas as pd

import config
from agents.analysis_agent import json_safe
from utils.media import is_bytes_column


def _column_profile(name: str, s: pd.Series, n: int) -> dict:
    missing = int(s.isna().sum())
    item = {"column": name, "missing": missing,
            "missing_pct": round(100 * missing / n, 1) if n else 0.0,
            "unique": None, "min": None, "max": None, "mean": None, "outliers": None, "top_value": None}
    try:
        item["unique"] = int(s.nunique(dropna=True))
    except TypeError:  # unhashable cells (lists/dicts)
        pass

    if pd.api.types.is_bool_dtype(s):
        item["type"] = "yes/no"
    elif pd.api.types.is_numeric_dtype(s):
        item["type"] = "number"
        if len(s.dropna()):
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            item.update(min=s.min(), max=s.max(), mean=s.mean(),
                        outliers=int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr else 0)
    else:
        item["type"] = "text"
        try:
            top = s.value_counts().head(1)
            if len(top):
                item["top_value"] = f"{str(top.index[0])[:40]} ({int(top.iloc[0])})"
        except TypeError:
            pass
    return item


def profile_frame(df: pd.DataFrame) -> dict:
    cols = [c for c in df.columns if c != config.JOIN_KEY and not is_bytes_column(df[c])]
    n = len(df)
    try:
        duplicates = int(df[cols].duplicated().sum())
    except TypeError:  # unhashable cells
        duplicates = None
    cells = n * len(cols)
    missing = int(df[cols].isna().sum().sum()) if cols else 0
    return json_safe({
        "rows": n,
        "columns": len(cols),
        "duplicate_rows": duplicates,
        "complete_cells_pct": round(100 * (1 - missing / cells), 1) if cells else 100.0,
        "column_profiles": [_column_profile(c, df[c], n) for c in cols],
    })
