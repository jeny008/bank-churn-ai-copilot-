from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, precision_recall_curve
)

from src.data import FEATURES, TARGET, load_or_create_data

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model_bundle.joblib"
REPORT_PATH = ROOT / "reports" / "evaluation_report.json"
CAT = ["geography", "gender"]
NUM = [x for x in FEATURES if x not in CAT]
RANDOM_STATE = 42


def build_preprocessor():
    return ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), NUM),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), CAT)
    ], sparse_threshold=0)


def build_candidates():
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=3,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300, max_depth=10, min_samples_leaf=3,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
    }


def choose_threshold(y_true, probabilities, beta=2.0):
    """Select threshold from training-only out-of-fold probabilities using F-beta."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    p, r = precision[:-1], recall[:-1]
    beta2 = beta ** 2
    f_beta = (1 + beta2) * p * r / (beta2 * p + r + 1e-12)
    # Ignore thresholds that produce effectively no positive predictions.
    valid = np.where((r > 0) & np.isfinite(f_beta))[0]
    if len(valid) == 0:
        return 0.5
    best_idx = valid[int(np.argmax(f_beta[valid]))]
    return float(thresholds[best_idx])


def metric_dict(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
    }


def train_models(force=False, cv_folds=5):
    if MODEL_PATH.exists() and not force:
        return joblib.load(MODEL_PATH)

    df = load_or_create_data()
    X, y = df[FEATURES], df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    models, cv_scores, thresholds, test_scores = {}, {}, {}, {}

    for name, estimator in build_candidates().items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator)
        ])
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring={"roc_auc": "roc_auc", "f1": "f1",
                     "precision": "precision", "recall": "recall"},
            n_jobs=1, return_train_score=False
        )
        # Out-of-fold probabilities on the training partition only.
        oof_prob = cross_val_predict(
            pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        threshold = choose_threshold(y_train.to_numpy(), oof_prob, beta=2.0)

        pipe.fit(X_train, y_train)
        test_prob = pipe.predict_proba(X_test)[:, 1]
        models[name] = pipe
        thresholds[name] = threshold
        cv_scores[name] = {
            key.replace("test_", ""): {
                "mean": float(np.mean(value)), "std": float(np.std(value))
            }
            for key, value in scores.items() if key.startswith("test_")
        }
        test_scores[name] = metric_dict(y_test, test_prob, threshold)

    best = max(cv_scores, key=lambda n: cv_scores[n]["roc_auc"]["mean"])
    bundle = {
        "models": models,
        "cv_scores": cv_scores,
        "test_scores": test_scores,
        "thresholds": thresholds,
        "best_model_name": best,
        "feature_names": FEATURES,
        "dataset_rows": int(len(df)),
        "dataset_source": "Public Bank Customer Churn Modelling dataset (GitHub mirror)",
        "cv_folds": int(cv_folds),
        "threshold_objective": "F2 score from training-only out-of-fold probabilities",
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps({
        k: v for k, v in bundle.items() if k != "models"
    }, indent=2))
    return bundle


def load_artifacts():
    if not MODEL_PATH.exists():
        return train_models()
    return joblib.load(MODEL_PATH)


def evaluate_models(models=None, df=None, bundle=None):
    if bundle is None and models is None:
        bundle = load_artifacts()
    if df is None:
        df = load_or_create_data()
    if bundle is not None:
        return bundle["test_scores"]
    X, y = df[FEATURES], df[TARGET].astype(int)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=.2, random_state=RANDOM_STATE, stratify=y
    )
    results = {}
    for name, model in models.items():
        probabilities = model.predict_proba(X_test)[:, 1]
        results[name] = metric_dict(y_test, probabilities, 0.5)
    return results


def predict_customer(model, customer):
    row = pd.DataFrame([customer])[FEATURES]
    return float(model.predict_proba(row)[0, 1])
