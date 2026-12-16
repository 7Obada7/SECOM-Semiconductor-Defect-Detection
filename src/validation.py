"""Nested cross-validation and controlled feature selection."""

import json, time
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterSampler, StratifiedKFold
from sklearn.metrics import average_precision_score
from secom_experiments import (
    load_training,
    outer_folds,
    metrics,
    train_predict,
    initial_config,
    SEED,
    FAMILIES,
    make_preprocessor,
    LogisticRegression,
)
from threadpoolctl import threadpool_limits
from secom_experiments import candidates

SPACE = {
    "LogisticRegression": {"C": [0.01, 0.1, 1.0, 10.0]},
    "XGBoost": {"max_depth": [2, 3, 4], "learning_rate": [0.03, 0.06, 0.1]},
    "LightGBM": {"num_leaves": [5, 7, 15], "learning_rate": [0.03, 0.06, 0.1]},
    "CatBoost": {"depth": [2, 3, 4], "learning_rate": [0.03, 0.06, 0.1]},
    "TabNet": {"n_d": [8, 16], "learning_rate": [0.005, 0.01, 0.02]},
}


def threshold(y, p):
    pos = y == 1
    scores = []
    for t in np.arange(0.05, 0.951, 0.05):
        pred = p >= t
        g = np.sqrt(pred[pos].mean() * (~pred[~pos]).mean())
        scores.append((g, -abs(t - 0.5), t))
    g, _, t = max(scores)
    return t, g


def search_family(family):
    X, y, ids, _ = load_training()
    folds = outer_folds(X, y, ids)
    space = dict(SPACE[family], k=[50, 100, None], weighted=[False, True])
    draws = list(ParameterSampler(space, n_iter=6, random_state=42))
    conf = []
    preds = []
    searches = []
    coefs = []
    for fold, (tr, va) in enumerate(folds, 1):
        a = X.iloc[tr]
        b = y[tr]
        inner = list(StratifiedKFold(3, shuffle=True, random_state=SEED + fold).split(a, b))
        trials = []
        for j, draw in enumerate(draws):
            cfg = initial_config(family)
            cfg.update(k=draw["k"], weighted=draw["weighted"])
            cfg["params"].update({k: draw[k] for k in SPACE[family]})
            p = np.full(len(b), np.nan)
            for h, (it, iv) in enumerate(inner, 1):
                p[iv] = train_predict(
                    family, cfg, a.iloc[it], b[it], a.iloc[iv], 42 + fold * 10 + h
                )[0]
            t, g = threshold(b, p)
            ap = average_precision_score(b, p)
            trials.append((g, ap, -j, t, cfg))
            searches.append(
                dict(
                    fold=fold,
                    candidate=j,
                    inner_gmean=g,
                    inner_ap=ap,
                    threshold=t,
                    config=json.dumps(cfg),
                )
            )
        _, _, negj, t, cfg = max(trials, key=lambda v: v[:3])
        p, sec, n = train_predict(family, cfg, a, b, X.iloc[va], 42 + fold)
        conf.append(
            dict(
                model=family,
                fold=fold,
                candidate=-negj,
                threshold=t,
                n_features=n,
                refit_seconds=sec,
                **metrics(y[va], p, t),
            )
        )
        preds.extend(
            dict(row_id=int(i), fold=fold, truth=int(v), p=pp, threshold=t, prediction=int(pp >= t))
            for i, v, pp in zip(ids[va], y[va], p)
        )
        if family == "LogisticRegression":
            pre = make_preprocessor(family, cfg)
            z = pre.fit_transform(a, b).astype("float32")
            m = LogisticRegression(
                **cfg["params"], solver="liblinear", max_iter=3000, random_state=42 + fold
            )
            w = (len(b) / (2 * np.bincount(b)))[b] if cfg["weighted"] else None
            m.fit(z, b, sample_weight=w)
            assert np.allclose(
                p, m.predict_proba(pre.transform(X.iloc[va]).astype("float32"))[:, 1]
            )
            coefs.extend(
                dict(fold=fold, sensor=s, coefficient=v)
                for s, v in zip(pre.get_feature_names_out(), m.coef_[0])
            )

    return conf, preds, searches, coefs


def run_search(dest):
    dest.mkdir(parents=True, exist_ok=True)
    collected = {key: [] for key in ["folds", "predictions", "trials", "coefficients"]}
    with threadpool_limits(1):
        for family in FAMILIES:
            print(family, flush=True)
            for key, records in zip(collected, search_family(family)):
                for item in records:
                    if key != "coefficients":
                        item["model"] = family
                    collected[key].append(item)
    for key, items in collected.items():
        pd.DataFrame(items).to_csv(dest / (key + ".csv"), index=False)


def run_comparison(dest):
    dest.mkdir(parents=True, exist_ok=True)
    X, y, ids, _ = load_training()
    folds = outer_folds(X, y, ids)
    rows = []
    preds = []
    abl = []
    with threadpool_limits(1):
        for family in FAMILIES:
            print(family, flush=True)
            for fold, (tr, va) in enumerate(folds, 1):
                a, b = X.iloc[tr], y[tr]
                inner = list(StratifiedKFold(3, shuffle=True, random_state=SEED + fold).split(a, b))
                start = time.perf_counter()
                trials = []
                for j, cfg in enumerate(candidates(family)):
                    probs = np.full(len(b), np.nan)
                    for h, (it, iv) in enumerate(inner, 1):
                        probs[iv] = train_predict(
                            family, cfg, a.iloc[it], b[it], a.iloc[iv], SEED + fold * 10 + h
                        )[0]
                    t, g = threshold(b, probs)
                    trials.append((g, average_precision_score(b, probs), -j, t, cfg))
                _, _, _, t, selected = max(trials, key=lambda z: z[:3])
                seconds = time.perf_counter() - start
                for phase, cfg, cutoff in [
                    ("initial", initial_config(family), 0.5),
                    ("tuned", selected, t),
                ]:
                    scores, sec, n = train_predict(family, cfg, a, b, X.iloc[va], SEED + fold)
                    rec = dict(
                        model=family,
                        fold=fold,
                        phase=phase,
                        threshold=cutoff,
                        config=json.dumps(cfg, sort_keys=True),
                        n_features=n,
                        refit_seconds=sec,
                        search_seconds=seconds if phase == "tuned" else 0,
                        **metrics(y[va], scores, cutoff),
                    )
                    rows.append(rec)
                    if phase == "initial":
                        abl.append(dict(rec, k="all", weighted=False))
                    for rid, label, score in zip(ids[va], y[va], scores):
                        preds.append(
                            dict(
                                model=family,
                                phase=phase,
                                fold=fold,
                                row_id=rid,
                                truth=label,
                                probability=float(score),
                                threshold=cutoff,
                                prediction=int(float(score) >= cutoff),
                            )
                        )
                for k in [50, 100]:
                    cfg = initial_config(family)
                    cfg["k"] = k
                    scores, sec, n = train_predict(family, cfg, a, b, X.iloc[va], SEED + fold)
                    abl.append(
                        dict(
                            model=family,
                            fold=fold,
                            k=k,
                            weighted=False,
                            threshold=0.5,
                            config=json.dumps(cfg, sort_keys=True),
                            n_features=n,
                            refit_seconds=sec,
                            **metrics(y[va], scores, 0.5),
                        )
                    )
    for key, items in [
        ("fold_results", rows),
        ("oof_predictions", preds),
        ("feature_ablation_folds", abl),
    ]:
        pd.DataFrame(items).to_csv(dest / (key + ".csv"), index=False)
