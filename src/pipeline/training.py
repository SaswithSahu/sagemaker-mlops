"""Model training: registry -> pipeline -> cross-validate -> tune -> fit -> persist.

The artifact this stage writes is the *whole* estimator — preprocessor and model
as a single fitted Pipeline. That matters for two reasons:

  * cross-validation refits the preprocessor inside every fold, so imputer
    medians and scaler statistics never see the held-out rows;
  * inference loads one object and calls predict(raw_df), so there is no way for
    serving to apply a different transform than training did.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate as sk_cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.config import settings
from src.core import get_logger
from src.pipeline import preprocessing

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelSpec:
    """An estimator plus the metadata needed to build and tune it."""

    estimator: type[BaseEstimator]
    task: str
    defaults: dict = field(default_factory=dict)
    search_space: dict = field(default_factory=dict)
    supports_class_weight: bool = False
    supports_proba: bool = True


# Search-space keys are prefixed "model__" because the estimator is a named step
# inside the full pipeline.
MODEL_REGISTRY: dict[str, ModelSpec] = {
    "random_forest": ModelSpec(
        RandomForestClassifier, "classification",
        defaults={"n_estimators": 300, "n_jobs": -1},
        search_space={
            "model__n_estimators": [200, 400, 800],
            "model__max_depth": [None, 8, 16],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", "log2", None],
        },
        supports_class_weight=True,
    ),
    "extra_trees": ModelSpec(
        ExtraTreesClassifier, "classification",
        defaults={"n_estimators": 300, "n_jobs": -1},
        search_space={
            "model__n_estimators": [200, 400, 800],
            "model__max_depth": [None, 8, 16],
            "model__min_samples_leaf": [1, 2, 4],
        },
        supports_class_weight=True,
    ),
    "gradient_boosting": ModelSpec(
        GradientBoostingClassifier, "classification",
        defaults={},
        search_space={
            "model__n_estimators": [100, 300],
            "model__learning_rate": [0.03, 0.1, 0.3],
            "model__max_depth": [2, 3, 5],
        },
    ),
    "logistic_regression": ModelSpec(
        LogisticRegression, "classification",
        defaults={"max_iter": 2000},
        search_space={
            "model__C": [0.01, 0.1, 1.0, 10.0],
            "model__penalty": ["l2"],
        },
        supports_class_weight=True,
    ),
    "svc": ModelSpec(
        SVC, "classification",
        defaults={"probability": True},
        search_space={
            "model__C": [0.1, 1.0, 10.0],
            "model__gamma": ["scale", "auto"],
            "model__kernel": ["rbf", "linear"],
        },
        supports_class_weight=True,
    ),
    "random_forest_regressor": ModelSpec(
        RandomForestRegressor, "regression",
        defaults={"n_estimators": 300, "n_jobs": -1},
        search_space={
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 8, 16],
        },
        supports_proba=False,
    ),
    "ridge": ModelSpec(
        Ridge, "regression",
        defaults={},
        search_space={"model__alpha": [0.1, 1.0, 10.0, 100.0]},
        supports_proba=False,
    ),
    "linear_regression": ModelSpec(
        LinearRegression, "regression",
        defaults={},
        supports_proba=False,
    ),
}


def get_spec(name: str | None = None) -> ModelSpec:
    """Look up a registry entry, failing with the list of valid names."""
    name = name or settings.model.name
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model {name!r}; available: {sorted(MODEL_REGISTRY)}")

    spec = MODEL_REGISTRY[name]
    if spec.task != settings.data.task:
        raise ValueError(
            f"model {name!r} is for {spec.task}, but data.task is {settings.data.task!r}"
        )
    return spec


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def build_model(name: str | None = None) -> BaseEstimator:
    """Instantiate the configured estimator: registry defaults <- config overrides."""
    cfg = settings.model
    spec = get_spec(name)

    params = {**spec.defaults, **cfg.params}

    # Only pass these when the estimator actually accepts them.
    accepted = spec.estimator().get_params()
    if "random_state" in accepted:
        params.setdefault("random_state", settings.data.random_state)
    if cfg.class_weight and spec.supports_class_weight:
        params.setdefault("class_weight", cfg.class_weight)
    elif cfg.class_weight:
        log.warning("%s does not support class_weight; ignoring", name or cfg.name)

    log.info("model: %s(%s)", spec.estimator.__name__,
             ", ".join(f"{k}={v!r}" for k, v in sorted(params.items())))
    return spec.estimator(**params)


def build_pipeline(schema: preprocessing.ColumnSchema, name: str | None = None) -> Pipeline:
    """preprocessor + model as one estimator, so CV refits the transform per fold."""
    return Pipeline([
        ("preprocess", preprocessing.build_preprocessor(schema)),
        ("model", build_model(name)),
    ])


def _make_cv():
    """Stratified folds for classification, plain KFold otherwise."""
    cfg, data = settings.model, settings.data
    splitter = StratifiedKFold if data.task == "classification" else KFold
    return splitter(n_splits=cfg.cv_folds, shuffle=True, random_state=data.random_state)


# --------------------------------------------------------------------------- #
# cross-validate / tune / fit
# --------------------------------------------------------------------------- #
def cross_validate(pipeline: Pipeline, X, y) -> dict:
    """Score the pipeline across folds. Returns a JSON-safe summary."""
    cfg = settings.model
    if not cfg.cross_validate:
        log.info("cross-validation disabled")
        return {}

    results = sk_cross_validate(
        pipeline, X, y,
        cv=_make_cv(),
        scoring=cfg.scoring,
        n_jobs=cfg.n_jobs,
        return_train_score=True,
        error_score="raise",
    )
    summary = {
        "scoring": cfg.scoring,
        "folds": cfg.cv_folds,
        "test_mean": float(np.mean(results["test_score"])),
        "test_std": float(np.std(results["test_score"])),
        "train_mean": float(np.mean(results["train_score"])),
        "fold_scores": [float(s) for s in results["test_score"]],
    }
    log.info("cv %s: %.4f +/- %.4f (train %.4f)", cfg.scoring,
             summary["test_mean"], summary["test_std"], summary["train_mean"])

    gap = summary["train_mean"] - summary["test_mean"]
    if gap > 0.1:
        log.warning("train-test gap %.3f suggests overfitting", gap)
    return summary


def tune(pipeline: Pipeline, X, y) -> tuple[Pipeline, dict]:
    """Optional hyperparameter search. Returns (best_pipeline, search_summary).

    Returns the pipeline untouched when ModelConfig.search is None, so the
    stage has the same shape whether or not tuning is enabled.
    """
    cfg = settings.model
    if not cfg.search:
        return pipeline, {}

    space = cfg.search_space or get_spec().search_space
    if not space:
        log.warning("search=%r but no search space for %s; skipping", cfg.search, cfg.name)
        return pipeline, {}

    common = dict(estimator=pipeline, cv=_make_cv(), scoring=cfg.scoring,
                  n_jobs=cfg.n_jobs, refit=True, error_score="raise")

    if cfg.search == "grid":
        search = GridSearchCV(param_grid=space, **common)
    elif cfg.search == "random":
        search = RandomizedSearchCV(param_distributions=space, n_iter=cfg.search_iter,
                                    random_state=settings.data.random_state, **common)
    else:
        raise ValueError(f"unknown search: {cfg.search!r} (grid|random|None)")

    log.info("%s search over %d params, scoring=%s", cfg.search, len(space), cfg.scoring)
    search.fit(X, y)

    summary = {
        "strategy": cfg.search,
        "best_score": float(search.best_score_),
        "best_params": {k: _jsonable(v) for k, v in search.best_params_.items()},
        "n_candidates": len(search.cv_results_["params"]),
    }
    log.info("best %s=%.4f with %s", cfg.scoring, summary["best_score"], summary["best_params"])
    return search.best_estimator_, summary


def fit(pipeline: Pipeline, X, y) -> Pipeline:
    """Final fit on the full training split."""
    log.info("fitting on %d rows x %d raw columns", len(X), X.shape[1])
    pipeline.fit(X, y)

    n_features = len(pipeline.named_steps["preprocess"].get_feature_names_out())
    log.info("fitted; model sees %d features", n_features)
    return pipeline


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #
def _jsonable(value):
    """numpy scalars and types are not JSON-serialisable; metadata must be."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, type):
        return value.__name__
    return value


def save_artifact(pipeline: Pipeline, splits: preprocessing.RawSplits,
                  metadata: dict | None = None, path=None) -> dict:
    """Persist the fitted pipeline plus everything evaluation and serving need."""
    import sklearn
    import joblib

    path = path or settings.paths.model
    settings.paths.ensure()

    encoder = splits.target_encoder
    bundle = {
        "pipeline": pipeline,
        "schema": splits.schema,
        "target_encoder": encoder,
        "feature_names": list(pipeline.named_steps["preprocess"].get_feature_names_out()),
        "classes": _jsonable(list(encoder.classes_)) if encoder is not None
                   else _jsonable(list(np.unique(splits.y_train))),
        "model_name": settings.model.name,
        "task": settings.data.task,
        "target": settings.data.target,
        "params": {k: _jsonable(v) for k, v in pipeline.named_steps["model"].get_params().items()},
        "train_rows": int(len(splits.X_train)),
        "random_state": settings.data.random_state,
        "sklearn_version": sklearn.__version__,
        **(metadata or {}),
    }
    joblib.dump(bundle, path)
    log.info("saved model -> %s", path)
    return bundle


def load_artifact(path=None) -> dict:
    """Load what save_artifact wrote. Used by evaluation and inference."""
    import sklearn
    import joblib

    path = path or settings.paths.model
    if not path.exists():
        raise FileNotFoundError(f"no model at {path}; run training first")

    bundle = joblib.load(path)
    if (fitted := bundle.get("sklearn_version")) != sklearn.__version__:
        log.warning("model was fitted with sklearn %s, running %s",
                    fitted, sklearn.__version__)

    log.info("loaded %s from %s (%d features)",
             bundle.get("model_name"), path, len(bundle.get("feature_names", [])))
    return bundle


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #
def load_splits(path=None) -> preprocessing.RawSplits:
    """Prefer the prepared SM_CHANNEL_* inputs; split the raw dataset otherwise.

    In a SageMaker pipeline the Processing step has already written train/ and
    validation/ channels, and re-splitting here would hand the model different
    rows than the Evaluation step scores against.
    """
    if (splits := preprocessing.load_channel_splits()) is not None:
        return splits

    log.info("no prepared channels found; splitting the raw dataset directly")
    return preprocessing.prepare(path)


def write_cv_metrics(metadata: dict, path=None) -> None:
    """Drop CV/search scores into SM_OUTPUT_DATA_DIR for the job's output.tar.gz."""
    import json

    path = path or settings.paths.training.output_data_dir / "training_metrics.json"
    settings.paths.ensure()
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    log.info("wrote training metrics -> %s", path)


def run(path=None, *, persist: bool = True) -> dict:
    """load splits -> build -> cross-validate -> tune -> fit -> save."""
    log.info("paths: %s", settings.paths.describe())
    splits = load_splits(path)

    pipeline = build_pipeline(splits.schema)
    cv_summary = cross_validate(pipeline, splits.X_train, splits.y_train)
    pipeline, search_summary = tune(pipeline, splits.X_train, splits.y_train)

    # A search already refits the best candidate on the whole training split.
    if not search_summary:
        pipeline = fit(pipeline, splits.X_train, splits.y_train)

    metadata = {"cv": cv_summary, "search": search_summary}
    if persist:
        bundle = save_artifact(pipeline, splits, metadata)
        # The fitted preprocessor is already inside `pipeline`, but serving code
        # that only wants the transform loads it from here.
        preprocessing.save_preprocessor(
            preprocessing.Dataset(
                X_train=splits.X_train, X_val=splits.X_val,
                y_train=splits.y_train, y_val=splits.y_val,
                preprocessor=pipeline.named_steps["preprocess"],
                schema=splits.schema, target_encoder=splits.target_encoder,
                feature_names=bundle["feature_names"],
            ),
            settings.paths.preprocessor,
        )
        write_cv_metrics(metadata)
        return bundle

    return {"pipeline": pipeline, "schema": splits.schema, **metadata}


if __name__ == "__main__":
    # Import under the real module name so pickled references resolve to
    # src.pipeline.* rather than __main__ (see preprocessing.py for the detail).
    from src.pipeline.training import run as _run

    _run()
