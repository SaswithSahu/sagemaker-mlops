"""Evaluation: score a persisted artifact and write a JSON report.

Runs standalone (`python -m src.pipeline.evaluation`) by reproducing the same
validation split training used — deterministic because preprocessing.prepare()
is driven by DataConfig.random_state. If that seed has changed since the model
was fitted, the artifact's recorded value no longer matches and the stage says
so rather than quietly scoring on rows the model was trained on.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.pipeline import Pipeline

from src.config import settings
from src.core import get_logger
from src.pipeline import preprocessing
from src.pipeline.training import load_artifact

log = get_logger(__name__)


@dataclass
class Report:
    """A scored model. `metrics` is the headline table; the rest is detail."""

    metrics: dict = field(default_factory=dict)
    per_class: dict = field(default_factory=dict)
    confusion_matrix: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    importance: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "metrics": self.metrics,
            "per_class": self.per_class,
            "confusion_matrix": self.confusion_matrix,
            "labels": self.labels,
            "importance": self.importance,
            "meta": self.meta,
        }


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def compute_metrics(y_true, y_pred, y_proba=None, *, task: str | None = None) -> dict:
    """Headline metrics for the configured task.

    Probability-based metrics are only added when y_proba is supplied, so an
    estimator without predict_proba degrades to the label metrics instead of
    failing.
    """
    task = task or settings.data.task

    if task == "regression":
        out = {
            "rmse": float(skm.root_mean_squared_error(y_true, y_pred)),
            "mae": float(skm.mean_absolute_error(y_true, y_pred)),
            "r2": float(skm.r2_score(y_true, y_pred)),
            "explained_variance": float(skm.explained_variance_score(y_true, y_pred)),
        }
        nonzero = np.asarray(y_true) != 0
        if nonzero.any():
            out["mape"] = float(skm.mean_absolute_percentage_error(
                np.asarray(y_true)[nonzero], np.asarray(y_pred)[nonzero]))
        return out

    n_classes = len(np.unique(y_true))
    average = "binary" if n_classes == 2 else "macro"

    out = {
        "accuracy": float(skm.accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(skm.balanced_accuracy_score(y_true, y_pred)),
        "precision": float(skm.precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": float(skm.recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1": float(skm.f1_score(y_true, y_pred, average=average, zero_division=0)),
        "f1_weighted": float(skm.f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "cohen_kappa": float(skm.cohen_kappa_score(y_true, y_pred)),
        "matthews_corrcoef": float(skm.matthews_corrcoef(y_true, y_pred)),
    }

    if y_proba is not None:
        proba = np.asarray(y_proba)
        try:
            out["log_loss"] = float(skm.log_loss(y_true, proba))
            if n_classes == 2:
                out["roc_auc"] = float(skm.roc_auc_score(y_true, proba[:, 1]))
                out["average_precision"] = float(skm.average_precision_score(y_true, proba[:, 1]))
            else:
                out["roc_auc_ovr"] = float(
                    skm.roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))
        except ValueError as exc:
            # e.g. a class present in train but absent from this split
            log.warning("skipping probability metrics: %s", exc)

    return out


def per_class_report(y_true, y_pred, labels=None) -> dict:
    """Precision/recall/F1/support per class."""
    if settings.data.task != "classification":
        return {}

    report = skm.classification_report(
        y_true, y_pred,
        target_names=[str(x) for x in labels] if labels else None,
        output_dict=True, zero_division=0,
    )
    return {k: v for k, v in report.items() if isinstance(v, dict)}


def confusion(y_true, y_pred, labels=None) -> tuple[list, list]:
    """Confusion matrix as nested lists, plus the label order it uses."""
    if settings.data.task != "classification":
        return [], []

    present = sorted(np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)])))
    matrix = skm.confusion_matrix(y_true, y_pred, labels=present)
    names = [str(labels[i]) if labels is not None and i < len(labels) else str(i)
             for i in present]

    log.info("confusion matrix (rows=true, cols=pred, order=%s):\n%s",
             names, pd.DataFrame(matrix, index=names, columns=names).to_string())
    return matrix.tolist(), names


# --------------------------------------------------------------------------- #
# explainability
# --------------------------------------------------------------------------- #
def feature_importance(pipeline: Pipeline, X=None, y=None,
                       feature_names: list[str] | None = None) -> list[dict]:
    """Ranked importances.

    Prefers the estimator's native attribute (free) and falls back to
    permutation importance (costs n_repeats refits of predict, but works for any
    estimator and is measured on held-out rows).
    """
    cfg = settings.model
    model = pipeline.named_steps["model"]
    names = feature_names or list(pipeline.named_steps["preprocess"].get_feature_names_out())

    scores = None
    kind = None

    if hasattr(model, "feature_importances_"):
        scores, kind = np.asarray(model.feature_importances_), "impurity"
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        scores = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
        kind = "abs_coef"

    if cfg.permutation_importance and X is not None and y is not None:
        try:
            from sklearn.inspection import permutation_importance as perm

            result = perm(pipeline, X, y,
                          n_repeats=cfg.importance_repeats,
                          random_state=settings.data.random_state,
                          scoring=cfg.scoring,
                          n_jobs=cfg.n_jobs)
            # Permutation runs on RAW columns, so it reports raw feature names.
            names, scores, kind = list(X.columns), result.importances_mean, "permutation"
        except Exception as exc:                      # noqa: BLE001 - informational
            log.warning("permutation importance failed (%s); using %s", exc, kind)

    if scores is None:
        log.info("model exposes no importances")
        return []

    ranked = sorted(
        ({"feature": n, "importance": float(s), "kind": kind} for n, s in zip(names, scores)),
        key=lambda d: abs(d["importance"]), reverse=True,
    )
    top = ranked[: cfg.top_k_importance]
    log.info("top features (%s): %s", kind,
             ", ".join(f"{d['feature']}={d['importance']:.4f}" for d in top[:5]))
    return top


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def save_report(report: Report, path=None) -> None:
    """Write the report as JSON."""
    path = path or settings.paths.metrics
    settings.paths.ensure()
    path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    log.info("saved report -> %s", path)


def evaluate(pipeline: Pipeline, X, y_true, *, labels=None,
             feature_names: list[str] | None = None, meta: dict | None = None) -> Report:
    """Score a fitted pipeline on one split. Reusable for train/val/test."""
    y_pred = pipeline.predict(X)

    y_proba = None
    if settings.data.task == "classification" and hasattr(pipeline, "predict_proba"):
        y_proba = pipeline.predict_proba(X)

    report = Report(
        metrics=compute_metrics(y_true, y_pred, y_proba),
        per_class=per_class_report(y_true, y_pred, labels),
        importance=feature_importance(pipeline, X, y_true, feature_names),
        meta={"rows": int(len(X)), **(meta or {})},
    )
    report.confusion_matrix, report.labels = confusion(y_true, y_pred, labels)

    log.info("metrics: %s", {k: round(v, 4) for k, v in report.metrics.items()})
    return report


def load_test_split(bundle: dict) -> preprocessing.RawSplits | None:
    """Read the labelled holdout from the evaluation job's test channel.

    Returns None when the channel is absent or carries no target column — an
    unlabelled file (like a Kaggle-style test.csv) cannot be scored, and
    silently reporting metrics on it would be worse than falling back.
    """
    paths = settings.paths.evaluation
    target = settings.data.target

    try:
        test_file = settings.paths.test_csv      # resolves inside paths.evaluation.test_dir
    except FileNotFoundError as exc:
        log.info("test channel unusable: %s", exc)
        return None

    if not test_file.exists():
        log.info("no test file under %s", paths.test_dir)
        return None

    df = preprocessing.load_raw(test_file)
    if target not in df.columns:
        log.warning("test file %s has no %r column - cannot score it; "
                    "falling back to the rebuilt validation split", test_file, target)
        return None

    df = preprocessing.clean(df)
    X, y_raw = preprocessing.split_xy(df)
    encoder = bundle.get("target_encoder")
    y = encoder.transform(y_raw) if encoder is not None else y_raw.to_numpy()

    schema: preprocessing.ColumnSchema = bundle["schema"]
    X = X.reindex(columns=schema.features)
    log.info("scoring the test channel: %d rows from %s", len(X), test_file)

    # Train side is unused on this path; mirror the test split to keep the shape.
    return preprocessing.RawSplits(
        X_train=X, X_val=X, y_train=y, y_val=y,
        schema=schema, target_encoder=encoder,
    )


def run(path=None, *, model_path=None, persist: bool = True) -> Report:
    """Score the artifact against the test channel, or the rebuilt val split.

    Reads the model from the evaluation job's model channel (SageMaker untars
    model.tar.gz into it) and writes evaluation.json to the output channel.
    """
    log.info("paths: %s", settings.paths.describe())

    bundle = load_artifact(model_path or settings.paths.evaluation.model_dir / "model.joblib")
    pipeline: Pipeline = bundle["pipeline"]

    if (test_splits := load_test_split(bundle)) is not None:
        report = run_on_splits(pipeline, test_splits, bundle)
        report.meta["split"] = "test"
        if persist:
            save_report(report)
        return report

    if (seed := bundle.get("random_state")) != settings.data.random_state:
        log.warning(
            "model was trained with random_state=%s but config says %s — the "
            "rebuilt validation split will NOT match the one held out at fit time",
            seed, settings.data.random_state,
        )

    splits = preprocessing.prepare(path)

    report = run_on_splits(pipeline, splits, bundle)
    if persist:
        save_report(report)
    return report


def run_on_splits(pipeline: Pipeline, splits: preprocessing.RawSplits,
                  bundle: dict | None = None) -> Report:
    """Score an in-memory pipeline against RawSplits — the path training uses."""
    bundle = bundle or {}
    encoder = splits.target_encoder or bundle.get("target_encoder")
    labels = list(encoder.classes_) if encoder is not None else bundle.get("classes")

    train_metrics = compute_metrics(
        splits.y_train, pipeline.predict(splits.X_train)
    )

    report = evaluate(
        pipeline, splits.X_val, splits.y_val,
        labels=labels,
        feature_names=bundle.get("feature_names"),
        meta={
            "model_name": bundle.get("model_name", settings.model.name),
            "task": settings.data.task,
            "target": settings.data.target,
            "split": "validation",
            "train_rows": int(len(splits.X_train)),
            "cv": bundle.get("cv", {}),
            "search": bundle.get("search", {}),
            "train_metrics": train_metrics,
        },
    )

    # Same overfitting check as training, but on the held-out split this time.
    key = "accuracy" if settings.data.task == "classification" else "r2"
    if key in report.metrics and key in train_metrics:
        gap = train_metrics[key] - report.metrics[key]
        log.info("train %s %.4f vs val %.4f (gap %.4f)", key,
                 train_metrics[key], report.metrics[key], gap)
        if gap > 0.1:
            log.warning("train-val gap %.3f on %s suggests overfitting", gap, key)

    return report


if __name__ == "__main__":
    # Import under the real module name so pickled references resolve to
    # src.pipeline.* rather than __main__ (see preprocessing.py for the detail).
    from src.pipeline.evaluation import run as _run

    _run()
