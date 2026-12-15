import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from ai import explain, safe_sql
from make_data import build
from model import split
from pipeline import FEATURES, add_features, run

ROW = {"branch_id": "B001", "risk_index": 80, "margin_3m": 7.0, "discount_pct": 16.0,
       "return_pct": 6.0, "stockout_days": 5}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data")
    df, ledger = build()
    df.to_csv(tmp / "raw.csv", index=False)
    clean, checks = run(tmp / "raw.csv", tmp / "t.duckdb")
    return clean, checks, ledger, tmp / "t.duckdb"


def test_every_injected_defect_is_counted(built):
    _, checks, ledger, _ = built
    assert checks == ledger


def test_clean_grain_is_one_row_per_branch_month(built):
    clean = built[0]
    assert len(clean) == 4320
    assert not clean.duplicated(["branch_id", "month"]).any()


def test_features_do_not_use_the_future(built):
    clean = built[0]
    past = clean[clean["month"] < "2024-07-01"].copy()
    again = add_features(past.drop(columns=["at_risk_next"]))
    key = ["branch_id", "month"]
    full = clean[clean["month"] < "2024-07-01"].set_index(key)[FEATURES]
    assert again.set_index(key)[FEATURES].equals(full)


def test_train_labels_stop_before_test_period(built):
    train, test = split(built[0])
    assert train["month"].max() < test["month"].min()
    assert (train["month"].max().to_period("M") + 1) < test["month"].min().to_period("M")


@pytest.mark.parametrize("query", [
    "DELETE FROM clean", "DROP TABLE clean", "SELECT 1; DROP TABLE clean",
    "COPY clean TO 'x.csv'", "ATTACH 'x.db'"])
def test_write_queries_are_rejected(built, query):
    with pytest.raises(Exception):
        safe_sql(built[3], query)


def test_reading_local_files_is_blocked(built):
    with pytest.raises(Exception):
        safe_sql(built[3], "SELECT * FROM read_csv_auto('ai.py')")


def test_select_works(built):
    assert safe_sql(built[3], "SELECT count(*) AS n FROM clean")["n"][0] == 4320


def test_no_key_uses_rules(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    text, source = explain(ROW)
    assert source == "rules" and "B001" in text


def test_api_failure_uses_rules():
    def broken(*a, **k):
        raise TimeoutError
    assert explain(ROW, api_key="x", post=broken)[1] == "rules"
