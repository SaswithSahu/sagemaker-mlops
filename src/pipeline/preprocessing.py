"""Dataset-agnostic preprocessing for tabular data.

The chain is config-driven (see config.settings.PreprocessConfig) and splits into
two halves, which is what keeps train and serve in parity:

  clean(df)            row-level, fit-time ONLY (dedupe, drop bad rows)
  build_preprocessor() column-level, lives INSIDE the persisted artifact, so
                       inference replays the exact same transform

Every step is present whether or not a given dataset needs it. A step whose
config is None/False degrades to a pass-through rather than vanishing from the
chain, so the same code serves a clean CSV and a messy one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from src.config import settings
from src.core import get_logger

log = get_logger(__name__)


class DataValidationError(ValueError):
    """Raised when incoming data breaks the dataset contract."""


# --------------------------------------------------------------------------- #
# schema
# --------------------------------------------------------------------------- #
@dataclass
class ColumnSchema:
    """Which column goes down which branch of the ColumnTransformer."""

    numeric: list[str] = field(default_factory=list)
    categorical: list[str] = field(default_factory=list)
    binary: list[str] = field(default_factory=list)
    datetime: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)

    @property
    def features(self) -> list[str]:
        return [*self.numeric, *self.binary, *self.categorical, *self.datetime]

    def summary(self) -> str:
        return (
            f"{len(self.numeric)} numeric, {len(self.binary)} binary, "
            f"{len(self.categorical)} categorical, {len(self.datetime)} datetime, "
            f"{len(self.dropped)} dropped"
        )


def infer_schema(X: pd.DataFrame) -> ColumnSchema:
    """Classify columns by dtype and cardinality.

    Explicit lists in DataConfig always win; whatever is left over is inferred,
    so a new dataset works with zero config and can be pinned down later.
    """
    cfg, prep = settings.data, settings.prep
    schema = ColumnSchema(
        numeric=[c for c in cfg.numeric_features if c in X.columns],
        categorical=[c for c in cfg.categorical_features if c in X.columns],
        binary=[c for c in cfg.binary_features if c in X.columns],
        datetime=[c for c in cfg.datetime_features if c in X.columns],
    )
    assigned = set(schema.features)

    for col in X.columns:
        if col in assigned:
            continue
        s = X[col]
        n_unique = int(s.nunique(dropna=True))

        if col in cfg.drop_features:
            schema.dropped.append(col)
        elif prep.drop_constant_columns and n_unique <= 1:
            log.info("dropping %s: constant", col)
            schema.dropped.append(col)
        elif pd.api.types.is_datetime64_any_dtype(s):
            schema.datetime.append(col)
        elif n_unique <= prep.infer_binary_max_unique:
            schema.binary.append(col)
        elif pd.api.types.is_numeric_dtype(s):
            # Low-cardinality integers are usually codes, not magnitudes.
            if pd.api.types.is_integer_dtype(s) and n_unique <= prep.infer_categorical_max_unique:
                schema.categorical.append(col)
            else:
                schema.numeric.append(col)
        elif n_unique > prep.max_cardinality:
            log.warning("dropping %s: cardinality %d > max_cardinality %d",
                        col, n_unique, prep.max_cardinality)
            schema.dropped.append(col)
        else:
            schema.categorical.append(col)

    log.info("inferred schema: %s", schema.summary())
    return schema


# --------------------------------------------------------------------------- #
# custom transformers — module-level classes so the artifact stays picklable
# --------------------------------------------------------------------------- #
class SentinelToNaN(BaseEstimator, TransformerMixin):
    """Turn domain sentinels (-999, 0, "unknown") into real NaN.

    Config maps column -> list of sentinel values; the key "*" applies to every
    column the transformer sees. Runs before imputation so those values get
    filled rather than treated as signal.
    """

    def __init__(self, sentinel_values: dict | None = None):
        # Stored verbatim, no `or {}` normalisation: sklearn's clone() asserts
        # that __init__ params come back out by identity, and CV clones the
        # pipeline for every fold.
        self.sentinel_values = sentinel_values

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(pd.DataFrame(X).columns)
        return self

    def transform(self, X):
        if not self.sentinel_values:
            return X
        X = pd.DataFrame(X).copy()
        for col, values in self.sentinel_values.items():
            targets = list(X.columns) if col == "*" else ([col] if col in X.columns else [])
            for c in targets:
                X[c] = X[c].replace(list(values), np.nan)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else self.feature_names_in_)


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Winsorise numeric columns to bounds learned on the training split.

    Clipping instead of dropping keeps the row count stable, which is what lets
    this sit inside the pipeline and run at inference time as well.
    """

    def __init__(self, method: str | None = "iqr", factor: float = 1.5,
                 quantiles: tuple[float, float] = (0.01, 0.99)):
        self.method = method
        self.factor = factor
        self.quantiles = quantiles

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns)

        if self.method is None:
            self.lower_ = self.upper_ = None
        elif self.method == "iqr":
            q1, q3 = X.quantile(0.25), X.quantile(0.75)
            iqr = q3 - q1
            self.lower_, self.upper_ = q1 - self.factor * iqr, q3 + self.factor * iqr
        elif self.method == "quantile":
            lo, hi = self.quantiles
            self.lower_, self.upper_ = X.quantile(lo), X.quantile(hi)
        else:
            raise ValueError(f"unknown outlier_method: {self.method!r}")
        return self

    def transform(self, X):
        if self.method is None:
            return X
        df = pd.DataFrame(X, columns=self.feature_names_in_)
        return df.clip(lower=self.lower_, upper=self.upper_, axis=1)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else self.feature_names_in_)


class DateTimeExpander(BaseEstimator, TransformerMixin):
    """Explode datetime columns into numeric calendar parts."""

    PARTS = ("year", "month", "day", "dayofweek", "hour")

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(pd.DataFrame(X).columns)
        return self

    def transform(self, X):
        df = pd.DataFrame(X)
        out = {}
        for col in df.columns:
            ts = pd.to_datetime(df[col], errors="coerce")
            for part in self.PARTS:
                out[f"{col}_{part}"] = getattr(ts.dt, part)
        return pd.DataFrame(out, index=df.index).astype("float64")

    def get_feature_names_out(self, input_features=None):
        cols = input_features if input_features is not None else self.feature_names_in_
        return np.asarray([f"{c}_{p}" for c in cols for p in self.PARTS])


# --------------------------------------------------------------------------- #
# load / validate / clean
# --------------------------------------------------------------------------- #
def load_raw(path=None, **read_kwargs) -> pd.DataFrame:
    """Read a CSV or Parquet source into a DataFrame."""
    path = path or settings.paths.train_csv

    if str(path).lower().endswith(".parquet"):
        df = pd.read_parquet(path, **read_kwargs)
    else:
        df = pd.read_csv(path, **read_kwargs)

    log.info("loaded %s -> %d rows x %d cols", path, *df.shape)
    return df


def validate(df: pd.DataFrame, *, require_target: bool = True) -> None:
    """Fail fast on anything that would silently corrupt a downstream stage."""
    cfg = settings.data

    if df.empty:
        raise DataValidationError("dataset is empty")

    if require_target and cfg.target not in df.columns:
        raise DataValidationError(
            f"target {cfg.target!r} missing; got {list(df.columns)}"
        )

    counts = pd.Index(df.columns).value_counts()
    if (dupes := counts[counts > 1]).any():
        raise DataValidationError(f"duplicate column names: {list(dupes.index)}")

    if all_null := [c for c in df.columns if df[c].isna().all()]:
        log.warning("columns are entirely null: %s", all_null)

    missing = df.isna().mean()
    for col, frac in missing[missing > 0].sort_values(ascending=False).items():
        log.info("missing: %s %.1f%%", col, frac * 100)

    if require_target and cfg.task == "classification":
        dist = df[cfg.target].value_counts()
        log.info("target distribution: %s", dist.to_dict())
        if len(dist) < 2:
            raise DataValidationError(f"target has a single class: {dist.to_dict()}")
        if (rare := dist[dist < 2]).any():
            log.warning("classes with <2 rows (stratify will fail): %s", rare.to_dict())


def clean(df: pd.DataFrame, *, require_target: bool = True) -> pd.DataFrame:
    """Row-level cleaning. Fit-time only — never call this at inference.

    Anything that changes the row count belongs here and NOT in the pipeline,
    because a transformer that drops rows desynchronises X from y.
    """
    cfg, prep = settings.data, settings.prep
    before = len(df)
    df = df.drop(columns=[c for c in cfg.id_columns if c in df.columns], errors="ignore")

    if prep.drop_duplicates:
        df = df.drop_duplicates()
        if n := before - len(df):
            log.info("dropped %d duplicate rows", n)

    if prep.max_missing_row_frac is not None:
        keep = df.isna().mean(axis=1) <= prep.max_missing_row_frac
        if n := int((~keep).sum()):
            log.info("dropped %d rows over %.0f%% missing", n, prep.max_missing_row_frac * 100)
        df = df[keep]

    if require_target and prep.drop_target_nulls and cfg.target in df.columns:
        mask = df[cfg.target].isna()
        if n := int(mask.sum()):
            log.info("dropped %d rows with a null target", n)
        df = df[~mask]

    if df.empty:
        raise DataValidationError("cleaning removed every row")

    log.info("clean: %d -> %d rows", before, len(df))
    return df.reset_index(drop=True)


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """Dataset-specific derived columns. Extension point — identity by default.

    This runs inside the persisted pipeline, so anything added here is applied
    at inference automatically. Must preserve row count and index, and must add
    columns deterministically (no fitting against the data).
    """
    if not settings.prep.engineer:
        return X
    return X


# --------------------------------------------------------------------------- #
# the transform chain
# --------------------------------------------------------------------------- #
_SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
    None: None,
}


def _numeric_branch() -> Pipeline:
    prep = settings.prep
    steps: list[tuple] = [
        ("impute", SimpleImputer(
            strategy=prep.numeric_impute,
            fill_value=prep.numeric_fill_value,
            add_indicator=prep.add_missing_indicator,
        )),
        ("outliers", OutlierClipper(prep.outlier_method, prep.outlier_factor,
                                    prep.outlier_quantiles)),
    ]
    if prep.scaler not in _SCALERS:
        raise ValueError(f"unknown scaler: {prep.scaler!r}")
    if (scaler := _SCALERS[prep.scaler]) is not None:
        steps.append(("scale", scaler()))
    return Pipeline(steps)


def _categorical_branch() -> Pipeline:
    prep = settings.prep

    if prep.encoder == "onehot":
        encoder = OneHotEncoder(
            handle_unknown=prep.handle_unknown,
            sparse_output=False,
            max_categories=prep.max_cardinality,
        )
    elif prep.encoder == "ordinal":
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        raise ValueError(f"unknown encoder: {prep.encoder!r}")

    return Pipeline([
        ("impute", SimpleImputer(strategy=prep.categorical_impute,
                                 fill_value=prep.categorical_fill_value)),
        ("encode", encoder),
    ])


def _binary_branch() -> Pipeline:
    """Impute only — a 0/1 flag needs neither scaling nor encoding."""
    return Pipeline([("impute", SimpleImputer(strategy="most_frequent"))])


def build_preprocessor(schema: ColumnSchema | None = None) -> Pipeline:
    """The full column-level transform, unfitted.

    sentinels -> feature engineering -> per-branch impute / clip / scale / encode.
    Returned as one Pipeline so it can be persisted and replayed as a unit.
    """
    prep = settings.prep
    schema = schema or ColumnSchema()

    branches = [
        ("num", _numeric_branch(), schema.numeric),
        ("bin", _binary_branch(), schema.binary),
        ("cat", _categorical_branch(), schema.categorical),
        ("dt", DateTimeExpander(), schema.datetime),
    ]
    column_transformer = ColumnTransformer(
        [(name, tf, cols) for name, tf, cols in branches if cols],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    pipeline = Pipeline([
        ("sentinels", SentinelToNaN(prep.sentinel_values)),
        ("engineer", FunctionTransformer(engineer_features, feature_names_out="one-to-one")),
        ("columns", column_transformer),
    ])
    return pipeline.set_output(transform="pandas")


# --------------------------------------------------------------------------- #
# splitting
# --------------------------------------------------------------------------- #
def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features from the target."""
    cfg = settings.data
    if cfg.target not in df.columns:
        raise DataValidationError(f"target {cfg.target!r} not in frame")

    drop = [cfg.target, *(c for c in cfg.id_columns if c in df.columns)]
    return df.drop(columns=drop), df[cfg.target]


def encode_target(y: pd.Series) -> tuple[np.ndarray, LabelEncoder | None]:
    """Label-encode a non-numeric classification target; pass anything else through."""
    if settings.data.task != "classification" or pd.api.types.is_numeric_dtype(y):
        return y.to_numpy(), None

    encoder = LabelEncoder().fit(y)
    log.info("encoded target classes: %s", list(encoder.classes_))
    return encoder.transform(y), encoder


def train_val_split(X: pd.DataFrame, y):
    """Stratified (classification) or plain hold-out split."""
    cfg = settings.data
    stratify = y if (cfg.stratify and cfg.task == "classification") else None

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        shuffle=cfg.shuffle,
        stratify=stratify,
    )
    log.info("split: train=%d val=%d (stratified=%s)", len(X_tr), len(X_val),
             stratify is not None)
    return X_tr, X_val, y_tr, y_val


# --------------------------------------------------------------------------- #
# artifact + orchestration
# --------------------------------------------------------------------------- #
@dataclass
class RawSplits:
    """Cleaned but UNtransformed splits.

    This is what the training stage wants: the preprocessor has to be fitted
    inside each CV fold, so it must receive raw columns. Handing training an
    already-transformed matrix would leak val/fold statistics into every score.
    """

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    schema: ColumnSchema
    target_encoder: LabelEncoder | None = None


@dataclass
class Dataset:
    """Everything the training stage needs, and nothing it has to re-derive."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    preprocessor: Pipeline
    schema: ColumnSchema
    target_encoder: LabelEncoder | None = None
    feature_names: list[str] = field(default_factory=list)


def save_preprocessor(dataset: Dataset, path=None) -> None:
    """Persist the fitted transform together with the schema it was fitted on."""
    import sklearn
    import joblib

    path = path or settings.paths.preprocessor
    settings.paths.ensure()
    joblib.dump(
        {
            "preprocessor": dataset.preprocessor,
            "schema": dataset.schema,
            "target_encoder": dataset.target_encoder,
            "feature_names": dataset.feature_names,
            "sklearn_version": sklearn.__version__,
        },
        path,
    )
    log.info("saved preprocessor -> %s", path)


def load_preprocessor(path=None) -> dict:
    """Load what save_preprocessor wrote. Used by the inference stage."""
    import sklearn
    import joblib

    path = path or settings.paths.preprocessor
    if not path.exists():
        raise FileNotFoundError(f"no preprocessor at {path}; run training first")

    bundle = joblib.load(path)
    if (fitted := bundle.get("sklearn_version")) != sklearn.__version__:
        log.warning("preprocessor was fitted with sklearn %s, running %s",
                    fitted, sklearn.__version__)

    log.info("loaded preprocessor from %s (%d features)", path, len(bundle["feature_names"]))
    return bundle


def transform(X: pd.DataFrame, bundle: dict | None = None) -> pd.DataFrame:
    """Apply an already-fitted transform to new data — the inference path.

    Reindexes onto the fitted schema so extra columns are ignored and absent
    ones arrive as NaN for the imputer, instead of blowing up on column order.
    """
    bundle = bundle or load_preprocessor()
    schema: ColumnSchema = bundle["schema"]

    if extra := [c for c in X.columns if c not in schema.features]:
        log.warning("ignoring unexpected columns: %s", extra)
    if absent := [c for c in schema.features if c not in X.columns]:
        log.warning("filling absent columns with NaN: %s", absent)

    return bundle["preprocessor"].transform(X.reindex(columns=schema.features))


def prepare(path=None) -> RawSplits:
    """load -> validate -> clean -> encode target -> infer schema -> split.

    Stops short of fitting anything, so both training (which needs raw columns
    for leak-free CV) and run() below can build on it. Deterministic given
    DataConfig.random_state, which is what lets evaluation reproduce the same
    validation split in a separate process.
    """
    df = load_raw(path)
    validate(df)
    df = clean(df)

    X_raw, y_raw = split_xy(df)
    y, target_encoder = encode_target(y_raw)

    schema = infer_schema(X_raw)
    X_raw = X_raw[schema.features]

    X_tr, X_val, y_tr, y_val = train_val_split(X_raw, y)
    return RawSplits(
        X_train=X_tr, X_val=X_val, y_train=y_tr, y_val=y_val,
        schema=schema, target_encoder=target_encoder,
    )


def write_splits(splits: RawSplits, output_dir=None) -> dict[str, str]:
    """Write cleaned-but-untransformed splits to the processing output channels.

    These files become the Training job's SM_CHANNEL_TRAIN / SM_CHANNEL_VALIDATION
    inputs. They deliberately carry raw columns plus the target: the training
    step refits the preprocessor inside every CV fold, so a transformed matrix
    here would leak fold statistics downstream.
    """
    paths = settings.paths.processing
    target = settings.data.target

    if output_dir is not None:
        output_dir = Path(output_dir)
        destinations = {"train": output_dir / "train", "validation": output_dir / "validation"}
    else:
        destinations = {"train": paths.train_out, "validation": paths.validation_out}

    frames = {
        "train": splits.X_train.assign(**{target: splits.y_train}),
        "validation": splits.X_val.assign(**{target: splits.y_val}),
    }

    written = {}
    for name, directory in destinations.items():
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f"{name}.csv"
        frames[name].to_csv(destination, index=False)
        written[name] = str(destination)
        log.info("wrote %s split: %d rows -> %s", name, len(frames[name]), destination)

    return written


def load_channel_splits() -> RawSplits | None:
    """Rebuild RawSplits from the Training job's input channels.

    Returns None when the channels are not populated, so the caller can fall
    back to splitting the raw dataset itself (the local path).
    """
    paths = settings.paths.training
    train_file = paths.train_dir / "train.csv"
    val_file = paths.validation_dir / "validation.csv"

    if not (train_file.exists() and val_file.exists()):
        return None

    target = settings.data.target
    train_df, val_df = pd.read_csv(train_file), pd.read_csv(val_file)
    log.info("using prepared channels: train=%s (%d rows), validation=%s (%d rows)",
             train_file, len(train_df), val_file, len(val_df))

    X_train, y_train = train_df.drop(columns=[target]), train_df[target]
    X_val, y_val = val_df.drop(columns=[target]), val_df[target]

    y_train_enc, encoder = encode_target(y_train)
    y_val_enc = encoder.transform(y_val) if encoder is not None else y_val.to_numpy()

    schema = infer_schema(X_train)
    return RawSplits(
        X_train=X_train[schema.features], X_val=X_val[schema.features],
        y_train=y_train_enc, y_val=y_val_enc,
        schema=schema, target_encoder=encoder,
    )


def run(path=None, *, persist: bool = True) -> Dataset:
    """Standalone preprocessing stage: prepare, fit the transform, write channels.

    The transform is fitted on the training split only; the validation split is
    transformed with those statistics, so no val information leaks in.
    """
    log.info("paths: %s", settings.paths.describe())
    splits = prepare(path)
    schema = splits.schema
    X_tr_raw, X_val_raw = splits.X_train, splits.X_val
    y_tr, y_val = splits.y_train, splits.y_val
    target_encoder = splits.target_encoder

    preprocessor = build_preprocessor(schema)
    X_tr = preprocessor.fit_transform(X_tr_raw, y_tr)
    X_val = preprocessor.transform(X_val_raw)

    log.info("transformed: %d raw -> %d model features",
             len(schema.features), X_tr.shape[1])

    dataset = Dataset(
        X_train=X_tr, X_val=X_val, y_train=y_tr, y_val=y_val,
        preprocessor=preprocessor, schema=schema,
        target_encoder=target_encoder, feature_names=list(X_tr.columns),
    )

    if persist:
        # The preprocessor lands in the model dir so it is tarred into
        # model.tar.gz alongside the model; the splits land in the processing
        # output channels for the Training step to pick up.
        save_preprocessor(dataset, settings.paths.processing.preprocessor_out / "preprocessor.joblib")
        save_preprocessor(dataset, settings.paths.preprocessor)
        write_splits(splits)

    return dataset


if __name__ == "__main__":
    # Delegate to the importable module rather than calling run() directly.
    # Under `python -m`, this file is loaded as "__main__", and the custom
    # transformers above would be pickled as "__main__.SentinelToNaN" —
    # unloadable from any other entrypoint. Importing under the real name makes
    # the artifact reference src.pipeline.preprocessing instead.
    from src.pipeline.preprocessing import run as _run

    _run()
