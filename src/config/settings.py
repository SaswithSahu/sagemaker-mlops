"""Central configuration — all paths, hyperparameters and constants live here.

Paths follow the SageMaker container contract, resolved by precedence:

    1. an explicit environment variable  (SM_CHANNEL_TRAIN, INPUT_DIR, ...)
    2. the /opt/ml container path        (only when /opt/ml exists)
    3. a repo-local directory            (so the same code runs on a laptop)

Each job type gets its own group because SageMaker hands them different
directories for the same logical thing — a Training job writes the model to
SM_MODEL_DIR, while the Evaluation *Processing* job reads that same model back
from /opt/ml/processing/input/model.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SM_ROOT = Path("/opt/ml")
IN_SAGEMAKER = SM_ROOT.exists()

# Container conventions, named once so nothing below hardcodes a string twice.
SM_PROCESSING_INPUT = SM_ROOT / "processing" / "input"
SM_PROCESSING_OUTPUT = SM_ROOT / "processing" / "output"
SM_MODEL = SM_ROOT / "model"
SM_OUTPUT_DATA = SM_ROOT / "output" / "data"
SM_INPUT_DATA = SM_ROOT / "input" / "data"


def resolve(env_var: str, container: Path, local: Path) -> Path:
    """Env var wins, then the container path when running in SageMaker, then local."""
    if value := os.environ.get(env_var):
        return Path(value)
    return container if IN_SAGEMAKER else local


@dataclass(frozen=True)
class ProcessingPaths:
    """Preprocessing job: /opt/ml/processing/{input,output}.

    Writes CLEANED BUT UNTRANSFORMED splits, because the training step refits
    the preprocessor inside every CV fold. Writing a transformed matrix here
    would leak fold statistics downstream.
    """

    input_dir: Path = field(default_factory=lambda: resolve(
        "INPUT_DIR", SM_PROCESSING_INPUT, ROOT / "data"))
    output_dir: Path = field(default_factory=lambda: resolve(
        "OUTPUT_DIR", SM_PROCESSING_OUTPUT, ROOT / "artifacts" / "processing"))

    @property
    def train_out(self) -> Path:
        return self.output_dir / "train"

    @property
    def validation_out(self) -> Path:
        return self.output_dir / "validation"

    @property
    def preprocessor_out(self) -> Path:
        return self.output_dir / "preprocessor"

    def writable(self) -> tuple[Path, ...]:
        return (self.output_dir, self.train_out, self.validation_out, self.preprocessor_out)


@dataclass(frozen=True)
class TrainingPaths:
    """Training job: SM_CHANNEL_* in, SM_MODEL_DIR out.

    SM_MODEL_DIR is the only directory SageMaker tars into model.tar.gz, so the
    preprocessor must be written there too — not to SM_OUTPUT_DATA_DIR — or
    serving will come up without it.
    """

    # The local defaults point at the Processing step's output, mirroring the
    # S3 wiring SageMaker sets up between the two steps — so running the stages
    # back to back locally exercises the same handoff.
    train_dir: Path = field(default_factory=lambda: resolve(
        "SM_CHANNEL_TRAIN", SM_INPUT_DATA / "train",
        ROOT / "artifacts" / "processing" / "train"))
    validation_dir: Path = field(default_factory=lambda: resolve(
        "SM_CHANNEL_VALIDATION", SM_INPUT_DATA / "validation",
        ROOT / "artifacts" / "processing" / "validation"))
    test_dir: Path = field(default_factory=lambda: resolve(
        "SM_CHANNEL_TEST", SM_INPUT_DATA / "test", ROOT / "data"))
    model_dir: Path = field(default_factory=lambda: resolve(
        "SM_MODEL_DIR", SM_MODEL, ROOT / "artifacts" / "models"))
    output_data_dir: Path = field(default_factory=lambda: resolve(
        "SM_OUTPUT_DATA_DIR", SM_OUTPUT_DATA, ROOT / "artifacts" / "output"))

    def writable(self) -> tuple[Path, ...]:
        return (self.model_dir, self.output_data_dir)


@dataclass(frozen=True)
class EvaluationPaths:
    """Evaluation job — a Processing job, so the model arrives as an INPUT.

    SageMaker untars model.tar.gz into the model channel, which is why this
    reads a plain directory rather than the archive.
    """

    model_dir: Path = field(default_factory=lambda: resolve(
        "MODEL_DIR", SM_PROCESSING_INPUT / "model", ROOT / "artifacts" / "models"))
    test_dir: Path = field(default_factory=lambda: resolve(
        "TEST_DIR", SM_PROCESSING_INPUT / "test", ROOT / "data"))
    output_dir: Path = field(default_factory=lambda: resolve(
        "EVAL_OUTPUT_DIR", SM_PROCESSING_OUTPUT, ROOT / "artifacts" / "reports"))

    def writable(self) -> tuple[Path, ...]:
        return (self.output_dir,)


@dataclass(frozen=True)
class Paths:
    """Facade over the per-job groups, plus the file-level names stages use."""

    root: Path = ROOT
    processing: ProcessingPaths = field(default_factory=ProcessingPaths)
    training: TrainingPaths = field(default_factory=TrainingPaths)
    evaluation: EvaluationPaths = field(default_factory=EvaluationPaths)
    logs: Path = field(default_factory=lambda: resolve(
        "LOG_DIR", SM_ROOT / "output" / "logs", ROOT / "logs"))

    # --- input files -------------------------------------------------------
    @property
    def train_csv(self) -> Path:
        return find_dataset(self.processing.input_dir, "train")

    @property
    def test_csv(self) -> Path:
        return find_dataset(self.evaluation.test_dir, "test")

    # --- output files ------------------------------------------------------
    @property
    def model(self) -> Path:
        return self.training.model_dir / "model.joblib"

    @property
    def preprocessor(self) -> Path:
        """Beside the model: both must travel together inside model.tar.gz."""
        return self.training.model_dir / "preprocessor.joblib"

    @property
    def reports(self) -> Path:
        return self.evaluation.output_dir

    @property
    def metrics(self) -> Path:
        """SageMaker Model Quality / condition steps look for evaluation.json."""
        return self.evaluation.output_dir / "evaluation.json"

    def ensure(self) -> None:
        """Create every writable directory. Idempotent, safe in-container."""
        for d in (*self.processing.writable(), *self.training.writable(),
                  *self.evaluation.writable(), self.logs):
            d.mkdir(parents=True, exist_ok=True)

    def describe(self) -> dict[str, str]:
        """Resolved paths, for logging at stage start — the first thing you want
        in CloudWatch when a job reads from the wrong place."""
        return {
            "mode": "sagemaker" if IN_SAGEMAKER else "local",
            "processing.input": str(self.processing.input_dir),
            "processing.output": str(self.processing.output_dir),
            "training.train": str(self.training.train_dir),
            "training.model_dir": str(self.training.model_dir),
            "evaluation.model": str(self.evaluation.model_dir),
            "evaluation.test": str(self.evaluation.test_dir),
            "evaluation.output": str(self.evaluation.output_dir),
        }


def find_dataset(directory: Path, stem: str) -> Path:
    """Locate a dataset inside a channel directory.

    SageMaker mounts a channel as a directory whose filename came from S3, so
    `<stem>.csv` may not exist. Fall back to the only tabular file present, and
    fail loudly if the choice is ambiguous.
    """
    directory = Path(directory)
    for suffix in (".csv", ".parquet"):
        if (candidate := directory / f"{stem}{suffix}").exists():
            return candidate

    if not directory.exists():
        return directory / f"{stem}.csv"          # let the reader raise with a real path

    found = sorted(p for p in directory.iterdir()
                   if p.suffix in {".csv", ".parquet"} and p.is_file())
    if len(found) == 1:
        return found[0]
    if not found:
        return directory / f"{stem}.csv"
    raise FileNotFoundError(
        f"no {stem}.csv in {directory} and {len(found)} candidates to choose from: "
        f"{[p.name for p in found]}"
    )


@dataclass(frozen=True)
class DataConfig:
    """Dataset contract. Leave the feature tuples empty to auto-infer the schema."""

    target: str = "price_range"
    id_columns: tuple[str, ...] = ("id",)        # never used as features
    task: str = "classification"                 # or "regression"

    # Explicit schema. Empty tuple => infer from dtype/cardinality at fit time.
    numeric_features: tuple[str, ...] = ()
    categorical_features: tuple[str, ...] = ()
    binary_features: tuple[str, ...] = ()
    datetime_features: tuple[str, ...] = ()
    drop_features: tuple[str, ...] = ()

    # Splitting
    test_size: float = 0.2
    random_state: int = 42
    stratify: bool = True                        # ignored for regression
    shuffle: bool = True


@dataclass(frozen=True)
class PreprocessConfig:
    """Every knob of the transform chain. Set a step to None/False to skip it."""

    # --- row-level cleaning (fit-time only, changes row count) ---
    drop_duplicates: bool = True
    drop_target_nulls: bool = True
    max_missing_row_frac: float | None = None    # e.g. 0.5 => drop rows >50% null

    # --- disguised missing values ---
    # Values that mean "unknown" in the source system. Applied per column, or to
    # every numeric column when the key is "*".
    sentinel_values: dict = field(default_factory=dict)
    # {"*": [-999], "sc_w": [0]}

    # --- imputation ---
    numeric_impute: str = "median"               # mean|median|most_frequent|constant
    numeric_fill_value: float = 0.0
    categorical_impute: str = "most_frequent"    # most_frequent|constant
    categorical_fill_value: str = "__missing__"
    add_missing_indicator: bool = False

    # --- outliers (numeric only, bounds learned on train) ---
    outlier_method: str | None = "iqr"           # iqr|quantile|None
    outlier_factor: float = 1.5                  # IQR multiplier
    outlier_quantiles: tuple[float, float] = (0.01, 0.99)

    # --- scaling ---
    scaler: str | None = "standard"              # standard|minmax|robust|None

    # --- categorical encoding ---
    encoder: str = "onehot"                      # onehot|ordinal
    max_cardinality: int = 30                    # above this => dropped at inference
    handle_unknown: str = "ignore"

    # --- schema inference thresholds ---
    infer_binary_max_unique: int = 2
    infer_categorical_max_unique: int = 15       # numeric col below this => categorical
    drop_constant_columns: bool = True

    # --- feature engineering hook (see preprocessing.engineer_features) ---
    engineer: bool = True


@dataclass(frozen=True)
class ModelConfig:
    """Estimator choice, cross-validation and the optional tuning search."""

    name: str = "random_forest"                  # see training.MODEL_REGISTRY
    params: dict = field(default_factory=dict)   # overrides the registry defaults
    class_weight: str | None = None              # "balanced" for skewed targets

    # --- cross-validation ---
    cv_folds: int = 5
    scoring: str = "accuracy"                    # any sklearn scorer name
    n_jobs: int = -1
    cross_validate: bool = True

    # --- hyperparameter search ---
    search: str | None = None                    # grid|random|None
    search_space: dict = field(default_factory=dict)  # {} => registry default
    search_iter: int = 20                        # random search only

    # --- evaluation ---
    permutation_importance: bool = True
    importance_repeats: int = 5
    top_k_importance: int = 20


@dataclass(frozen=True)
class LogConfig:
    level: str = "INFO"
    fmt: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    to_file: bool = True
    filename: str = "pipeline.log"


@dataclass(frozen=True)
class Settings:
    paths: Paths = field(default_factory=Paths)
    data: DataConfig = field(default_factory=DataConfig)
    prep: PreprocessConfig = field(default_factory=PreprocessConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    log: LogConfig = field(default_factory=LogConfig)


settings = Settings()


# --------------------------------------------------------------------------- #
# runtime overrides
# --------------------------------------------------------------------------- #
SM_HYPERPARAMETERS = SM_ROOT / "input" / "config" / "hyperparameters.json"

_GROUPS = ("data", "prep", "model", "log")


def apply_hyperparameters(values: dict) -> dict:
    """Apply SageMaker hyperparameters onto the frozen config, in place.

    SageMaker serialises every hyperparameter as a STRING, so values are parsed
    as JSON where possible ("5" -> 5, "true" -> True, "[1,2]" -> [1, 2]) and
    left as text otherwise. Keys may be dotted ("model.cv_folds") or bare
    ("cv_folds"), in which case the owning group is looked up.

    Returns the overrides that were actually applied; unknown keys are logged
    and skipped rather than silently dropped, because a typo'd hyperparameter in
    a tuning job would otherwise look like it had taken effect.
    """
    import dataclasses
    import json
    import logging

    log = logging.getLogger("pipeline.config")
    applied: dict = {}
    unknown: list[str] = []

    for raw_key, raw_value in (values or {}).items():
        # SageMaker reserves its own underscore-prefixed keys.
        if raw_key.startswith("_") or raw_key in {"sagemaker_program", "sagemaker_job_name"}:
            continue

        value = raw_value
        if isinstance(raw_value, str):
            try:
                value = json.loads(raw_value)
            except (ValueError, TypeError):
                value = raw_value

        if "." in raw_key:
            group_name, _, attr = raw_key.partition(".")
        else:
            group_name, attr = None, raw_key
            for candidate in _GROUPS:
                if hasattr(getattr(settings, candidate), attr):
                    group_name = candidate
                    break

        group = getattr(settings, group_name, None) if group_name else None
        if group is None or not hasattr(group, attr):
            unknown.append(raw_key)
            continue

        object.__setattr__(settings, group_name,
                           dataclasses.replace(group, **{attr: value}))
        applied[f"{group_name}.{attr}"] = value

    if applied:
        log.info("applied hyperparameters: %s", applied)
    if unknown:
        log.warning("ignored unknown hyperparameters: %s", unknown)
    return applied


def load_hyperparameters(path: Path | None = None) -> dict:
    """Read and apply /opt/ml/input/config/hyperparameters.json when present."""
    import json

    path = Path(path) if path else SM_HYPERPARAMETERS
    if not path.exists():
        return {}
    return apply_hyperparameters(json.loads(path.read_text(encoding="utf-8")))
