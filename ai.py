"""Read-only SQL and plain-English explanations with a rule-based fallback."""
import os
import duckdb
import requests

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
URL = "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent"


def safe_sql(db_path, query, limit=500):
    """Run exactly one SELECT on a read-only connection with file access disabled."""
    statements = duckdb.extract_statements(query)
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        raise ValueError("Only a single SELECT statement is allowed.")
    con = duckdb.connect(str(db_path), read_only=True,
                         config={"enable_external_access": False})
    try:
        return con.execute(statements[0]).df().head(limit)
    finally:
        con.close()


def rule_text(row):
    reasons = []
    if row["margin_3m"] < 10:
        reasons.append(f"3-month margin is low ({row['margin_3m']:.1f}%)")
    if row["discount_pct"] > 14:
        reasons.append(f"discounting is high ({row['discount_pct']:.1f}%)")
    if row["return_pct"] > 5.5:
        reasons.append(f"returns are high ({row['return_pct']:.1f}%)")
    if row["stockout_days"] >= 4:
        reasons.append(f"stock-outs are frequent ({row['stockout_days']:.0f} days)")
    why = "; ".join(reasons) or "no single warning sign stands out"
    return f"Branch {row['branch_id']} has a risk index of {row['risk_index']:.0f}/100: {why}."


def explain(row, api_key=None, post=requests.post):
    """Return (text, source). Only this branch's monthly figures are sent."""
    fallback = rule_text(row)
    key = api_key or os.getenv("GEMINI_API_KEY")
    if not key:
        return fallback, "rules"
    keys = ["risk_index", "margin_3m", "discount_pct", "return_pct", "stockout_days"]
    facts = ", ".join(f"{k}={row[k]:.1f}" for k in keys)
    prompt = ("You write for a business manager. In at most 3 short sentences, say why this "
              "branch may be at risk and one thing to check. Use only these figures, do not "
              f"invent causes or numbers. {facts}")
    try:
        r = post(URL.format(MODEL), headers={"x-goog-api-key": key},
                 json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=20)
        r.raise_for_status()
        text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        return (text, "gemini") if text else (fallback, "rules")
    except Exception:
        return fallback, "rules"
