"""Statistical test, regression diagnostics, anomaly flags and forecast."""
import numpy as np
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from pipeline import run

DRIVERS = ["discount_pct", "return_pct", "stockout_days"]


def discount_test(df, cut=12.0):
    d = df.dropna(subset=["margin_pct"])
    high, low = d[d["discount_pct"] > cut]["margin_pct"], d[d["discount_pct"] <= cut]["margin_pct"]
    r = stats.mannwhitneyu(high, low)
    return {"cut": cut, "median_high": round(high.median(), 2),
            "median_low": round(low.median(), 2), "p_value": float(r.pvalue)}


def regression(df):
    d = df.dropna(subset=["margin_pct"] + DRIVERS)
    X = sm.add_constant(d[DRIVERS])
    fit = sm.OLS(d["margin_pct"], X).fit(cov_type="cluster", cov_kwds={"groups": d["branch_id"]})
    vif = {c: round(variance_inflation_factor(X.values, i), 2)
           for i, c in enumerate(X.columns) if c != "const"}
    return {"coef": fit.params.round(3).to_dict(), "r2": round(fit.rsquared, 3), "vif": vif}


def anomalies(df, z=3.0):
    """Months far from the same branch's previous 6 months."""
    g = df.groupby("branch_id")["margin_pct"]
    mean = g.transform(lambda s: s.shift(1).rolling(6, min_periods=6).mean())
    std = g.transform(lambda s: s.shift(1).rolling(6, min_periods=6).std())
    score = (df["margin_pct"] - mean) / std
    return df.loc[score < -z, ["branch_id", "region", "month", "margin_pct"]]


def forecast(df, horizon=6):
    """Holt-Winters on total revenue, checked against same-month-last-year."""
    s = df.groupby("month")["revenue"].sum().asfreq("MS")
    train, test = s[:-horizon], s[-horizon:]
    fit = ExponentialSmoothing(train, trend="add", seasonal="add", seasonal_periods=12,
                               initialization_method="estimated").fit()
    mape = lambda p: round(float(np.mean(np.abs((test.values - p) / test.values)) * 100), 2)
    return {"holt_winters_mape": mape(fit.forecast(horizon).values),
            "seasonal_naive_mape": mape(s.shift(12)[-horizon:].values)}


if __name__ == "__main__":
    df, _ = run()
    print("test", discount_test(df))
    print("regression", regression(df))
    print("anomalies", len(anomalies(df)))
    print("forecast", forecast(df))
