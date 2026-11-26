"""Run all ten stocks and write solutions/predictions.csv.

    python3 solutions/run_all.py

Needs only the libraries in requirements.txt.
"""
import importlib
from pathlib import Path

import pandas as pd
from common import report

rows = []
for k in range(1, 11):
    res = report(importlib.import_module(f"stock_{k:02d}").solve())
    p, s, w = res["prediction"], res["sigma"], res["sigma95"]
    rows.append({
        "stock": k,
        "prediction": round(p, 2),
        "sigma": round(s, 2),
        "low_68": round(p - s, 2), "high_68": round(p + s, 2),
        "low_95": round(p - w, 2), "high_95": round(p + w, 2),
        "notebook_recipe": round(res["baseline"], 2),
        "notebook_rmse": round(res["baseline_rmse"], 2),
        "note": res["note"],
    })

out = Path(__file__).resolve().parent / "predictions.csv"
table = pd.DataFrame(rows)
table.to_csv(out, index=False)
print()
print(table.drop(columns="note").to_string(index=False))
print(f"\nsaved {out}")
