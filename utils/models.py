"""
The exact models used for predictive utility, defined in ONE place with a plain-language
specification that the app displays. Anything not listed is the library default of the
installed version (versions are recorded in the report).
"""
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config

SEED = config.RANDOM_SEED


def _xgb_classifier(n_classes):
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=200, random_state=SEED, eval_metric="logloss" if n_classes == 2 else "mlogloss")


def _xgb_regressor():
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=200, random_state=SEED, objective="reg:squarederror")


def classification_models():
    spec = {
        "Logistic Regression": (lambda k: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                                "Features standardised, then LogisticRegression(max_iter=2000). Fully interpretable (one coefficient per feature)."),
        "Random Forest": (lambda k: RandomForestClassifier(n_estimators=200, random_state=SEED, class_weight="balanced"),
                          f"RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state={SEED})."),
        "XGBoost": (_xgb_classifier, f"XGBClassifier(n_estimators=200, random_state={SEED}, eval_metric=logloss or mlogloss)."),
    }
    return {n: f for n, (f, _) in spec.items()}, {n: d for n, (_, d) in spec.items()}


def regression_models():
    spec = {
        "Linear Regression": (lambda: make_pipeline(StandardScaler(), LinearRegression()),
                              "Features standardised, then ordinary least squares. Fully interpretable."),
        "Random Forest": (lambda: RandomForestRegressor(n_estimators=200, random_state=SEED),
                          f"RandomForestRegressor(n_estimators=200, random_state={SEED})."),
        "XGBoost": (_xgb_regressor, f"XGBRegressor(n_estimators=200, random_state={SEED}, objective=reg:squarederror)."),
    }
    return {n: f for n, (f, _) in spec.items()}, {n: d for n, (_, d) in spec.items()}
