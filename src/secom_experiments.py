"""SECOM: nested validation for five model families; no holdout evaluation."""

from pathlib import Path
import json, hashlib, warnings, random, time
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    auc,
    confusion_matrix,
)


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
FAMILIES = ["LogisticRegression", "XGBoost", "LightGBM", "CatBoost", "TabNet"]


class TrainingColumnFilter(TransformerMixin, BaseEstimator):
    def __init__(self, max_missing_fraction=0.5):
        self.max_missing_fraction = max_missing_fraction

    def fit(self, X, y=None):
        self.columns_ = X.columns[
            (X.isna().mean() <= self.max_missing_fraction) & (X.nunique(dropna=True) > 1)
        ].tolist()
        if not self.columns_:
            raise ValueError("No usable columns remain")
        return self

    def transform(self, X):
        return X.loc[:, self.columns_].copy()

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)


def load_training():
    manifest = json.loads((ROOT / "data/split_manifest.json").read_text())
    for name, expected in manifest["raw_hashes"].items():
        actual = hashlib.sha256((ROOT / "data/raw" / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Data hash mismatch: {name}")
    raw_X = pd.read_csv(ROOT / "data/raw/secom.data", sep=r"\s+", header=None)
    raw_labels = pd.read_csv(ROOT / "data/raw/secom_labels.data", sep=r"\s+", header=None)
    assert raw_X.shape == (1567, 590)
    raw_X.columns = [f"sensor_{i + 1:03d}" for i in range(raw_X.shape[1])]
    raw_y = raw_labels[0].eq(1).astype(int)
    ids = np.asarray(manifest["train_row_ids"])
    test_ids = np.asarray(manifest["test_row_ids"])
    assert set(ids).isdisjoint(test_ids)
    assert len(ids) == 1096 and len(test_ids) == 471
    # Holdout arrays are never returned to the training/evaluation code.
    return raw_X.iloc[ids].reset_index(drop=True), raw_y.iloc[ids].to_numpy(), ids, manifest


def outer_folds(X, y, ids):
    table = pd.read_csv(ROOT / "data/cv_folds.csv").set_index("row_id")
    assignments = table.loc[ids, "validation_fold"].to_numpy()
    folds = [
        (np.flatnonzero(assignments != i), np.flatnonzero(assignments == i)) for i in range(1, 6)
    ]
    # Saved fold assignments must match the seeded stratified split.
    regenerated = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    assert all(
        np.array_equal(a, c) and np.array_equal(b, d) for (a, b), (c, d) in zip(folds, regenerated)
    )
    return folds


def metrics(y, probability, threshold=0.5):
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    precision, recall_curve, _ = precision_recall_curve(y, probability)
    return dict(
        accuracy=accuracy_score(y, prediction),
        precision=precision_score(y, prediction, zero_division=0),
        recall=recall,
        specificity=specificity,
        f1=f1_score(y, prediction, zero_division=0),
        gmean=float(np.sqrt(recall * specificity)),
        roc_auc=roc_auc_score(y, probability),
        average_precision=average_precision_score(y, probability),
        pr_auc_trapezoid=auc(recall_curve, precision),
        tn=int(tn),
        fp=int(fp),
        fn=int(fn),
        tp=int(tp),
    )


def initial_config(family):
    settings = {
        "LogisticRegression": {"C": 1.0},
        "XGBoost": {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1, "reg_lambda": 1.0},
        "LightGBM": {
            "n_estimators": 100,
            "num_leaves": 15,
            "max_depth": 4,
            "learning_rate": 0.1,
            "reg_lambda": 1.0,
        },
        "CatBoost": {"iterations": 100, "depth": 4, "learning_rate": 0.1, "l2_leaf_reg": 3.0},
        "TabNet": {"n_d": 8, "n_a": 8, "max_epochs": 30, "learning_rate": 0.02},
    }
    return {"k": None, "weighted": False, "params": settings[family]}


def candidates(family):
    # Same three feature-budget candidates for all families.
    base = initial_config(family)
    result = []
    for index, k in enumerate([None, 50, 100]):
        cfg = json.loads(json.dumps(base))
        cfg.update(k=k, weighted=True)
        adjustments = {
            "LogisticRegression": [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}],
            "XGBoost": [
                dict(max_depth=2, learning_rate=0.05),
                dict(max_depth=3, learning_rate=0.05),
                dict(max_depth=2, reg_lambda=10.0),
            ],
            "LightGBM": [
                dict(num_leaves=7, max_depth=3),
                dict(num_leaves=7, max_depth=3, learning_rate=0.05),
                dict(num_leaves=15, max_depth=4, reg_lambda=10.0),
            ],
            "CatBoost": [
                dict(depth=3, l2_leaf_reg=10.0),
                dict(depth=4, l2_leaf_reg=10.0),
                dict(depth=3, learning_rate=0.05),
            ],
            "TabNet": [
                dict(n_d=8, n_a=8, learning_rate=0.01),
                dict(n_d=8, n_a=8, learning_rate=0.02),
                dict(n_d=16, n_a=16, learning_rate=0.01),
            ],
        }
        cfg["params"].update(adjustments[family][index])
        result.append(cfg)
    return result


def make_preprocessor(family, cfg):
    return Pipeline(
        [
            ("column_filter", TrainingColumnFilter()),
            ("imputer", SimpleImputer(strategy="median")),
            ("constant_filter", VarianceThreshold()),
            (
                "scaler",
                StandardScaler() if family in ["LogisticRegression", "TabNet"] else "passthrough",
            ),
            ("selector", SelectKBest(f_classif, k=cfg["k"]) if cfg["k"] else "passthrough"),
        ]
    )


def train_predict(family, cfg, X_fit, y_fit, X_eval, seed):
    random.seed(seed)
    np.random.seed(seed)
    start = time.perf_counter()
    pre = make_preprocessor(family, cfg)
    fit = pre.fit_transform(X_fit, y_fit).astype(np.float32)
    ev = pre.transform(X_eval).astype(np.float32)
    parameters = cfg["params"].copy()
    sample_weight = None
    counts = np.bincount(y_fit, minlength=2)
    if cfg["weighted"]:
        class_weights = len(y_fit) / (2 * counts)
        sample_weight = class_weights[y_fit]
    if family == "LogisticRegression":
        model = LogisticRegression(
            **parameters, solver="liblinear", max_iter=3000, random_state=seed
        )
    elif family == "XGBoost":
        from xgboost import XGBClassifier

        model = XGBClassifier(
            **parameters,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=1,
            random_state=seed,
            verbosity=0,
        )
    elif family == "LightGBM":
        from lightgbm import LGBMClassifier

        model = LGBMClassifier(
            **parameters,
            objective="binary",
            verbosity=-1,
            n_jobs=1,
            deterministic=True,
            force_col_wise=True,
            random_state=seed,
        )
    elif family == "CatBoost":
        from catboost import CatBoostClassifier

        model = CatBoostClassifier(
            **parameters,
            loss_function="Logloss",
            verbose=False,
            thread_count=1,
            random_seed=seed,
            allow_writing_files=False,
        )
    elif family == "TabNet":
        import torch
        from pytorch_tabnet.tab_model import TabNetClassifier

        torch.set_num_threads(1)
        torch.manual_seed(seed)
        epochs = parameters.pop("max_epochs")
        lr = parameters.pop("learning_rate")
        model = TabNetClassifier(
            **parameters,
            n_steps=3,
            n_shared=1,
            n_independent=1,
            seed=seed,
            verbose=0,
            device_name="cpu",
            optimizer_params={"lr": lr},
            lambda_sparse=1e-3,
            mask_type="sparsemax",
        )
        loss = (
            torch.nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))
            if cfg["weighted"]
            else None
        )
        # Fixed epoch budget: no outer validation data is used for early stopping.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No early stopping will be performed.*")
            model.fit(
                fit,
                y_fit,
                max_epochs=epochs,
                patience=0,
                batch_size=128,
                virtual_batch_size=64,
                num_workers=0,
                drop_last=False,
                loss_fn=loss,
            )
    else:
        raise ValueError(family)
    if family != "TabNet":
        model.fit(fit, y_fit, sample_weight=sample_weight)
    fit_seconds = time.perf_counter() - start
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
        prob = model.predict_proba(ev)[:, 1]
    assert np.isfinite(prob).all()
    assert np.logical_and(prob >= 0, prob <= 1).all()
    return prob, fit_seconds, fit.shape[1]
