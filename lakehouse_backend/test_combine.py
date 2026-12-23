"""Quick self-check for pipeline/combine.merge_frames. Run: python test_combine.py"""

import pandas as pd

from pipeline.combine import merge_frames

orders = pd.DataFrame({"id": [0, 1, 2], "customer_id": [10, 11, 99], "amount": [5.0, 7.0, 9.0]})
customers = pd.DataFrame({"id": [0, 1], "customer_id": [10, 11], "name": ["Asha", "Ravi"]})
returns = pd.DataFrame({"id": [0], "order_ref": ["A1"], "amount": [3.0]})

# stack: different columns allowed, source tracked, fresh unique id
s = merge_frames([("orders", orders), ("returns", returns)], "stack", None)
assert len(s) == 4 and s["id"].tolist() == [0, 1, 2, 3]
assert s["_source_dataset"].tolist() == ["orders"] * 3 + ["returns"]
assert s["order_ref"].isna().sum() == 3 and s["customer_id"].isna().sum() == 1

# joins on a shared column
assert len(merge_frames([("o", orders), ("c", customers)], "inner", "customer_id")) == 2
left = merge_frames([("o", orders), ("c", customers)], "left", "customer_id")
assert len(left) == 3 and left["name"].isna().sum() == 1
assert left["id"].tolist() == [0, 1, 2]

# clashing column names are kept, not overwritten
j = merge_frames([("o", orders), ("r", returns.assign(customer_id=[10]))], "inner", "customer_id")
assert {"amount", "amount_2"} <= set(j.columns)

# bad input is rejected
for args in ([("o", orders)], "stack", None), ([("o", orders), ("c", customers)], "left", None), \
            ([("o", orders), ("r", returns)], "inner", "customer_id"):
    try:
        merge_frames(*args)
        raise SystemExit(f"expected ValueError for {args[1:]}")
    except ValueError:
        pass

print("combine OK")
