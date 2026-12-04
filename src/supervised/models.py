"""Model pipelines for binary classification."""

from collections.abc import Sequence

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


def build_pipeline(
    model_name: str,
    feature_columns: Sequence[str],
    log_columns: Sequence[str],
    seed: int,
) -> Pipeline:
    """Build a preprocessing and classification pipeline for the given model name."""
    feature_list = list(feature_columns)
    log_set = set(log_columns)
    missing_log_cols = [col for col in log_columns if col not in set(feature_list)]
    if missing_log_cols:
        raise ValueError(
            f"log_columns missing from feature_columns: {missing_log_cols}"
        )

    if model_name == "soft_voting":
        estimators = [
            (member, build_pipeline(member, feature_list, log_columns, seed))
            for member in ("logistic_unweighted", "random_forest", "xgboost")
        ]
        return Pipeline(
            steps=[("classifier", VotingClassifier(estimators=estimators, voting="soft"))]
        )

    log_cols = [col for col in feature_list if col in log_set]
    other_cols = [col for col in feature_list if col not in log_set]

    transformers: list[tuple[str, object, list[str]]] = []
    if log_cols:
        transformers.append(
            (
                "log1p",
                FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                log_cols,
            )
        )
    if other_cols:
        transformers.append(("passthrough", "passthrough", other_cols))

    if model_name == "dummy":
        estimator = DummyClassifier(strategy="prior")
    elif model_name == "logistic":
        estimator = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
    elif model_name == "logistic_unweighted":
        estimator = LogisticRegression(
            class_weight=None,
            max_iter=1000,
            random_state=seed,
        )
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=20,
            max_features="sqrt",
            class_weight=None,
            random_state=seed,
            n_jobs=-1,
        )
    elif model_name == "extra_trees":
        estimator = ExtraTreesClassifier(
            n_estimators=300,
            min_samples_leaf=20,
            max_features="sqrt",
            class_weight=None,
            random_state=seed,
            n_jobs=-1,
        )
    elif model_name == "xgboost":
        estimator = XGBClassifier(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=1,
            eval_metric="aucpr",
            random_state=seed,
            n_jobs=-1,
        )
    elif model_name == "adaboost":
        estimator = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2, random_state=seed),
            n_estimators=200,
            learning_rate=0.5,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unsupported model_name: {model_name!r}")

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("classifier", estimator),
        ]
    )
