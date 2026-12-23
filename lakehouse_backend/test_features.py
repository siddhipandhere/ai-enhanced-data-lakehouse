"""Self-checks for dataset picking, data profile and the Gold cache. Run: python test_features.py"""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import config
from medallion import gold
from pipeline.profile import profile_frame
from pipeline.routing import pick_dataset

# ---- pick_dataset: matches names/columns, refuses to guess on ties or no match
sales = {"table_name": "t1", "original_name": "sales_2025.csv", "gold_status": "ready",
         "columns": ["id", "order_id", "revenue", "region"]}
people = {"table_name": "t2", "original_name": "employees.xlsx", "gold_status": "ready",
          "columns": ["id", "name", "salary", "department"]}
pending = {"table_name": "t3", "original_name": "revenue_old.csv", "gold_status": "running",
           "columns": ["revenue"]}
assert pick_dataset("total revenue by region?", [sales, people, pending])["table_name"] == "t1"
assert pick_dataset("average salary per department", [sales, people])["table_name"] == "t2"
assert pick_dataset("how many orders were placed", [sales, people])["table_name"] == "t1"  # plural
assert pick_dataset("tell me something interesting", [sales, people]) is None
assert pick_dataset("revenue", [pending]) is None

# ---- profile_frame
df = pd.DataFrame({  # rows 4 and 5 are identical apart from id
    "id": range(6),
    "price": [10.0, 11.0, 12.0, 11.0, 10.0, 10.0],
    "city": ["A", "A", None, "B", "A", "A"],
    "flag": [True, False, True, True, False, False],
})
p = profile_frame(df)
assert p["rows"] == 6 and p["columns"] == 3 and p["duplicate_rows"] == 1
cols = {c["column"]: c for c in p["column_profiles"]}
assert cols["city"]["missing"] == 1 and cols["city"]["type"] == "text" and cols["city"]["top_value"].startswith("A")
assert cols["flag"]["type"] == "yes/no" and cols["price"]["type"] == "number"
df2 = pd.DataFrame({"id": range(6), "price": [10.0, 11.0, 12.0, 11.0, 10.0, 1000.0]})
assert {c["column"]: c for c in profile_frame(df2)["column_profiles"]}["price"]["outliers"] == 1
assert profile_frame(pd.DataFrame({"id": []}))["rows"] == 0  # empty table doesn't crash

# ---- Gold cache: second read is served from memory; a changed file is re-read;
# editing a returned frame never alters the cached one.
reads = []
real_read = pd.read_parquet
pd.read_parquet = lambda path: (reads.append(str(path)), pd.DataFrame({"id": [1, 2], "v": [3, 4]}))[1]
old_dir = config.GOLD_DIR
try:
    config.GOLD_DIR = Path(tempfile.mkdtemp())
    f = config.GOLD_DIR / "demo.parquet"
    f.write_bytes(b"a")
    first = gold.load_gold_table("demo")
    first["extra"] = 1
    again = gold.load_gold_table("demo")
    assert len(reads) == 1 and "extra" not in again.columns
    f.write_bytes(b"changed!")
    gold.load_gold_table("demo")
    assert len(reads) == 2
    for i in range(5):  # cache stays small
        (config.GOLD_DIR / f"t{i}.parquet").write_bytes(b"x")
        gold.load_gold_table(f"t{i}")
    assert len(gold._GOLD_CACHE) == gold._GOLD_CACHE_MAX
finally:
    pd.read_parquet = real_read
    config.GOLD_DIR = old_dir

print("features OK")
