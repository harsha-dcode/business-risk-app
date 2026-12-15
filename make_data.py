"""Generate SYNTHETIC monthly branch data with known, injected defects."""
import numpy as np
import pandas as pd

SEED = 42


def build(seed=SEED):
    rng = np.random.default_rng(seed)
    months = pd.date_range("2023-01-01", "2025-12-01", freq="MS")
    regions = ["North", "South", "East", "West"]
    rows = []
    for b in range(1, 121):
        region = regions[b % 4]
        size = rng.lognormal(3.0, 0.4)          # revenue scale, INR lakh
        discipline = rng.normal(0, 1)           # hidden branch quality
        stress = 0.0                            # persists month to month
        for m in months:
            stress = 0.65 * stress + rng.normal(0, 1)
            season = 1 + 0.12 * np.sin(2 * np.pi * (m.month - 7) / 12)
            trend = 1 + 0.006 * len(rows) / 120
            discount = np.clip(10 + 2.5 * stress - 1.5 * discipline + rng.normal(0, 1.5), 0, 35)
            returns = np.clip(4 + 0.9 * stress + rng.normal(0, 0.8), 0, 15)
            stockout = int(np.clip(rng.poisson(max(0.2, 2 + stress)), 0, 20))
            revenue = size * season * trend * rng.lognormal(0, 0.08)
            margin = (16 - 0.45 * (discount - 10) - 0.8 * (returns - 4)
                      - 0.4 * (stockout - 2) + rng.normal(0, 2))
            rows.append([f"B{b:03d}", region, m.date().isoformat(), round(revenue, 2),
                         round(revenue * (1 - margin / 100), 2), round(discount, 2),
                         round(returns, 2), stockout, int(rng.poisson(max(0.5, 5 + 1.5 * stress)))])
    cols = ["branch_id", "region", "month", "revenue", "cost", "discount_pct",
            "return_pct", "stockout_days", "complaints"]
    df = pd.DataFrame(rows, columns=cols)

    # Injected defects, on non-overlapping rows so each can be counted.
    idx = rng.permutation(len(df))
    miss, neg, variant, dup = idx[:60], idx[60:75], idx[75:175], idx[175:205]
    df.loc[miss, "complaints"] = np.nan
    df.loc[neg, "revenue"] = -df.loc[neg, "revenue"]
    df.loc[variant, "region"] = " " + df.loc[variant, "region"].str.upper()
    df = pd.concat([df, df.loc[dup]], ignore_index=True)
    ledger = {"missing_complaints": 60, "negative_revenue": 15,
              "region_variants": 100, "duplicate_rows": 30}
    return df, ledger


if __name__ == "__main__":
    import json, pathlib
    out = pathlib.Path(__file__).parent / "data"
    df, ledger = build()
    df.to_csv(out / "raw_branch_monthly.csv", index=False)
    (out / "defect_ledger.json").write_text(json.dumps(ledger, indent=2))
    print(len(df), "rows", ledger)
