"""Freeze configurations using training data first, then score the fixed holdout."""

import json, os
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, ParameterSampler
from scipy.stats import binomtest
from validation import SPACE, threshold
from secom_experiments import (
    ROOT,
    SEED,
    FAMILIES,
    initial_config,
    train_predict,
    load_training,
    outer_folds,
    metrics,
)
from threadpoolctl import threadpool_limits


def cv_ranking(X, y, ids, validation):
    folds = outer_folds(X, y, ids)
    rows = []
    frame = pd.read_csv(validation / "predictions.csv", float_precision="round_trip")
    for family in FAMILIES:
        p = frame.loc[frame.model == family].set_index("row_id")
        if not p.index.is_unique or set(p.index) != set(ids):
            raise ValueError(f"Incomplete rows: {family}")
        vals = []
        for i, (_, va) in enumerate(folds, 1):
            a = p.loc[ids[va]]
            if (
                not np.array_equal(a.truth, y[va])
                or not (a.fold == i).all()
                or a.threshold.nunique() != 1
            ):
                raise ValueError(f"Invalid labels/folds/threshold: {family}")
            if not np.isfinite(a.p).all() or not a.p.between(0, 1).all():
                raise ValueError("Invalid probability")
            if not np.array_equal((a.p >= a.threshold).astype(int), a.prediction):
                raise ValueError("Invalid predictions")
            vals.append(metrics(y[va], a.p.to_numpy(), a.threshold.iloc[0]))
        rows.append(
            dict(
                model=family,
                cv_gmean=np.mean([v["gmean"] for v in vals]),
                cv_ap=np.mean([v["average_precision"] for v in vals]),
            )
        )
    return sorted(rows, key=lambda r: (-r["cv_gmean"], -r["cv_ap"], r["model"]))


def select(family, X, y):
    """All six candidates are evaluated on training-only out-of-fold predictions."""
    choices = []
    splits = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(X, y))
    for j, draw in enumerate(
        ParameterSampler(
            dict(SPACE[family], k=[50, 100, None], weighted=[False, True]),
            n_iter=6,
            random_state=SEED,
        )
    ):
        cfg = initial_config(family)
        cfg.update(k=draw["k"], weighted=draw["weighted"])
        cfg["params"].update({k: draw[k] for k in SPACE[family]})
        p = np.empty(len(y))
        for i, (tr, va) in enumerate(splits):
            p[va] = train_predict(family, cfg, X.iloc[tr], y[tr], X.iloc[va], SEED + i)[0]
        t, g = threshold(y, p)
        choices.append(
            dict(
                candidate=j,
                config=cfg,
                threshold=t,
                inner_gmean=g,
                inner_ap=average_precision_score(y, p),
            )
        )
    return max(choices, key=lambda d: (d["inner_gmean"], d["inner_ap"], -d["candidate"]))


def freeze(dest, validation):
    LOCK = dest / "frozen_models.json"
    if LOCK.exists():
        return json.loads(LOCK.read_text())
    X, y, ids, manifest = load_training()
    ranking = cv_ranking(X, y, ids, validation)
    with threadpool_limits(1):
        models = {f: select(f, X, y) for f in FAMILIES}
    record = dict(
        primary=ranking[0]["model"],
        ranking=ranking,
        models=models,
        raw_hashes=manifest["raw_hashes"],
        train_ids=ids.tolist(),
        test_ids=manifest["test_row_ids"],
    )
    dest.mkdir(exist_ok=True)
    tmp = LOCK.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2))
    os.replace(tmp, LOCK)
    return record


def evaluate(dest):
    LOCK = dest / "frozen_models.json"
    if (dest / "metrics.csv").is_file():
        return pd.read_csv(dest / "metrics.csv")
    if not LOCK.exists():
        raise ValueError("Missing frozen training configuration.")
    X, y, ids, m = load_training()
    plan = json.loads(LOCK.read_text())
    test = m["test_row_ids"]
    assert (
        ids.tolist() == plan["train_ids"]
        and test == plan["test_ids"]
        and m["raw_hashes"] == plan["raw_hashes"]
    )
    raw = ROOT / "data" / "raw"
    Z = pd.read_csv(raw / "secom.data", sep=r"\s+", header=None).iloc[test].copy()
    Z.columns = X.columns
    preds = pd.DataFrame({"row_id": test})
    rows = []
    with threadpool_limits(1):
        for f in FAMILIES:
            c = plan["models"][f]
            p, sec, n = train_predict(f, c["config"], X, y, Z, SEED)
            preds[f + "_p"] = p
            preds[f] = (p >= c["threshold"]).astype(int)
            rows.append(
                dict(
                    model=f,
                    primary=(f == plan["primary"]),
                    threshold=c["threshold"],
                    n_features=n,
                    refit_seconds=sec,
                )
            )
    truth = (
        pd.read_csv(raw / "secom_labels.data", sep=r"\s+", header=None)
        .iloc[test, 0]
        .eq(1)
        .astype(int)
        .to_numpy()
    )
    preds["truth"] = truth
    for r in rows:
        r.update(metrics(truth, preds[r["model"] + "_p"].to_numpy(), r["threshold"]))
    scores = pd.DataFrame(rows)
    # One pre-specified paired test vs LR: best non-LR family by training CV.
    # McNemar tests overall error discordance, not G-mean; no test-set selection.
    challenger = next(r["model"] for r in plan["ranking"] if r["model"] != "LogisticRegression")
    a = preds.LogisticRegression == truth
    b = preds[challenger] == truth
    n1 = int((a & ~b).sum())
    n2 = int((b & ~a).sum())
    summary = dict(
        comparator=challenger,
        baseline="LogisticRegression",
        baseline_only_correct=n1,
        comparator_only_correct=n2,
        p_value=binomtest(n1, n1 + n2, 0.5).pvalue if n1 + n2 else 1.0,
    )
    preds.to_csv(dest / "predictions.csv", index=False)
    (dest / "paired_mcnemar.json").write_text(json.dumps(summary, indent=2))
    scores.to_csv(dest / "metrics.csv", index=False)
    return scores
