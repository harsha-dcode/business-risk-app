"""Load raw CSV into DuckDB, validate, clean, and build features."""
import pathlib
import duckdb
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).parent
RAW = ROOT / "data" / "raw_branch_monthly.csv"
DB = ROOT / "data" / "risk.duckdb"
RISK_MARGIN = 8.0   # next month below this margin % counts as "at risk"
FEATURES = ["margin_pct", "margin_3m", "margin_change", "discount_pct", "return_pct",
            "stockout_days", "complaints", "revenue_growth"]

CLEAN_SQL = """
CREATE TABLE clean AS
SELECT DISTINCT
    branch_id,
    upper(substr(trim(region), 1, 1)) || lower(substr(trim(region), 2)) AS region,
    CAST(month AS DATE) AS month,
    CASE WHEN revenue > 0 THEN revenue END AS revenue,
    cost, discount_pct, return_pct, stockout_days, complaints
FROM raw
"""


def validate(con):
    one = lambda q: con.execute(q).fetchone()[0]
    return {
        "duplicate_rows": one("SELECT count(*) - (SELECT count(*) FROM (SELECT DISTINCT * FROM raw)) FROM raw"),
        "missing_complaints": one("SELECT count(*) FROM (SELECT DISTINCT * FROM raw) WHERE complaints IS NULL"),
        "negative_revenue": one("SELECT count(*) FROM (SELECT DISTINCT * FROM raw) WHERE revenue <= 0"),
        "region_variants": one("""SELECT count(*) FROM (SELECT DISTINCT * FROM raw)
                                  WHERE region NOT IN ('North','South','East','West')"""),
    }


def add_features(clean):
    df = clean.sort_values(["branch_id", "month"]).reset_index(drop=True)
    df["margin_pct"] = (df["revenue"] - df["cost"]) / df["revenue"] * 100
    g = df.groupby("branch_id")
    # Only current and past months are used, so no future information leaks in.
    df["margin_3m"] = g["margin_pct"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["margin_change"] = g["margin_pct"].diff()
    df["revenue_growth"] = df["revenue"] / g["revenue"].shift(1) - 1
    nxt = g["margin_pct"].shift(-1)
    df["at_risk_next"] = np.where(nxt.isna(), np.nan, (nxt < RISK_MARGIN).astype(float))
    return df


def risk_index(df):
    """Composite 0-100 index: average percentile rank of four warning signs."""
    parts = pd.DataFrame({
        "low_margin": (-df["margin_3m"]).rank(pct=True),
        "discount": df["discount_pct"].rank(pct=True),
        "returns": df["return_pct"].rank(pct=True),
        "stockouts": df["stockout_days"].rank(pct=True),
    })
    return (parts.mean(axis=1) * 100).round(1)


def run(raw=RAW, db=DB):
    db = pathlib.Path(db)
    db.unlink(missing_ok=True)
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE raw AS SELECT * FROM read_csv_auto(?)", [str(raw)])
    checks = validate(con)
    con.execute(CLEAN_SQL)
    df = add_features(con.execute("SELECT * FROM clean").df())
    df["risk_index"] = risk_index(df)
    con.execute("CREATE TABLE features AS SELECT * FROM df")
    con.close()
    return df, checks


if __name__ == "__main__":
    df, checks = run()
    print("rows after cleaning:", len(df))
    print("checks:", checks)
