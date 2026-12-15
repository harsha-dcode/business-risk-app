"""Predict which branches fall below the margin threshold next month."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline import FEATURES, run

TEST_START = "2025-01-01"


def split(df):
    data = df.dropna(subset=["at_risk_next"]).sort_values(["month", "branch_id"])
    # The last training month's label is the first test month, so drop it.
    train = data[data["month"] < "2024-12-01"]
    test = data[data["month"] >= TEST_START]
    return train, test


def logistic():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000, class_weight="balanced"))


def forest(seed=42, **params):
    params = {"n_estimators": 200, "max_depth": 6, "min_samples_leaf": 10, **params}
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(random_state=seed, n_jobs=-1,
                                                class_weight="balanced", **params))


def tune(train, trials=20):
    """Optuna search on time-ordered folds of the training data only."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(t):
        model = forest(max_depth=t.suggest_int("max_depth", 2, 10),
                       min_samples_leaf=t.suggest_int("min_samples_leaf", 1, 50),
                       n_estimators=t.suggest_int("n_estimators", 100, 300, step=50))
        return cross_val_score(model, train[FEATURES], train["at_risk_next"],
                               cv=TimeSeriesSplit(3), scoring="roc_auc").mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=trials)
    return study.best_params


def top_share(test, score, share=0.10):
    """Precision and recall if the team reviews the riskiest 10% of branches each month."""
    t = test.assign(score=np.asarray(score))
    picked = t.sort_values("score", ascending=False).groupby("month").head(
        int(round(t["branch_id"].nunique() * share)))
    hits = picked["at_risk_next"].sum()
    return round(float(hits / len(picked)), 3), round(float(hits / t["at_risk_next"].sum()), 3)


def metrics(test, score):
    y = test["at_risk_next"]
    precision, recall = top_share(test, score)
    return {"roc_auc": round(roc_auc_score(y, score), 3),
            "avg_precision": round(average_precision_score(y, score), 3),
            "precision_top10": precision, "recall_top10": recall}


def evaluate(model, train, test):
    model.fit(train[FEATURES], train["at_risk_next"])
    return metrics(test, model.predict_proba(test[FEATURES])[:, 1])


def baseline(test):
    """No model: rank branches by this month's margin, lowest first."""
    return metrics(test, -test["margin_pct"].fillna(test["margin_pct"].median()))


def stability(train, test, params, seeds=(1, 2, 3, 4, 5)):
    aucs = [evaluate(forest(seed=s, **params), train, test)["roc_auc"] for s in seeds]
    return {"mean_auc": round(float(np.mean(aucs)), 4), "std_auc": round(float(np.std(aucs)), 4)}


def importance(model, test):
    r = permutation_importance(model, test[FEATURES], test["at_risk_next"],
                               scoring="roc_auc", n_repeats=5, random_state=42)
    return sorted(zip(FEATURES, r.importances_mean.round(4).tolist()), key=lambda x: -x[1])


if __name__ == "__main__":
    import sys
    df, _ = run()
    train, test = split(df)
    print("train", len(train), "test", len(test),
          "test at-risk rate", round(test["at_risk_next"].mean(), 3))
    print("baseline", baseline(test))
    print("logistic", evaluate(logistic(), train, test))
    params = tune(train) if "--tune" in sys.argv else {}
    rf = forest(**params)
    print("forest", params or "(default settings)", evaluate(rf, train, test))
    print("stability", stability(train, test, params))
    print("importance", importance(rf, test))
