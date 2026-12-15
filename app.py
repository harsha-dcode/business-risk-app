"""Streamlit app: streamlit run app.py"""
import streamlit as st

from ai import explain, safe_sql
from analysis import anomalies, discount_test, forecast, regression
from model import baseline, evaluate, importance, logistic, split
from pipeline import DB, run

st.set_page_config(page_title="Branch Risk Analytics", layout="wide")
st.title("Branch Risk Analytics")
st.caption("Synthetic data. This shows the method, not real business results.")


@st.cache_data
def load():
    df, checks = run()
    train, test = split(df)
    model = logistic()
    scores = {"Logistic regression": evaluate(model, train, test), "Baseline (current margin)": baseline(test)}
    return df, checks, scores, importance(model, test)


df, checks, scores, imp = load()
overview, risk, stats_tab, sql_tab = st.tabs(["Overview", "Risk", "Statistics", "SQL"])

with overview:
    a, b, c = st.columns(3)
    a.metric("Revenue (INR lakh)", f"{df['revenue'].sum():,.0f}")
    b.metric("Average margin %", f"{df['margin_pct'].mean():.1f}")
    c.metric("Branches", df["branch_id"].nunique())
    st.line_chart(df.groupby("month")["revenue"].sum())
    st.subheader("Data quality checks on the raw file")
    st.table(checks)

with risk:
    latest = df[df["month"] == df["month"].max()].sort_values("risk_index", ascending=False)
    region = st.selectbox("Region", ["All"] + sorted(latest["region"].unique()))
    if region != "All":
        latest = latest[latest["region"] == region]
    st.dataframe(latest[["branch_id", "region", "risk_index", "margin_pct", "discount_pct",
                         "return_pct", "stockout_days"]].head(15), hide_index=True)
    branch = st.selectbox("Explain a branch", latest["branch_id"])
    if st.button("Explain"):
        text, source = explain(latest[latest["branch_id"] == branch].iloc[0])
        st.write(text)
        st.caption(f"Source: {source}")
    st.subheader("Model quality on 2025 (not seen in training)")
    st.table(scores)
    st.bar_chart(dict(imp))

with stats_tab:
    st.write("Discount above 12% vs the rest (Mann-Whitney)", discount_test(df))
    st.write("Margin drivers (OLS, errors clustered by branch)", regression(df))
    st.write("Unusual margin drops", anomalies(df))
    st.write("Revenue forecast error, last 6 months (MAPE %)", forecast(df))

with sql_tab:
    query = st.text_area("One SELECT query", "SELECT region, round(avg(margin_pct), 2) AS margin\nFROM features GROUP BY region ORDER BY margin")
    if st.button("Run"):
        try:
            st.dataframe(safe_sql(DB, query), hide_index=True)
        except Exception as e:
            st.error(str(e))
