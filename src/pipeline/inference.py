"""Predict on new data with the persisted artifact."""

import pandas as pd

from src.config import settings
from src.core.logging import get_logger

log = get_logger(__name__)


class Predictor:
    """Loads the artifact once, serves many requests."""

    def __init__(self, model_path=None):
        """TODO: load pipeline + metadata, cache on the instance."""
        raise NotImplementedError

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """TODO: drop id, apply the same feature engineering, assert column contract."""
        raise NotImplementedError

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """TODO: return predicted price_range labels."""
        raise NotImplementedError

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        """TODO: return per-class probabilities."""
        raise NotImplementedError


def predict_file(input_path=None, output_path=None):
    """TODO: batch scoring over data/test.csv -> id,price_range CSV."""
    raise NotImplementedError


def run():
    """Entrypoint for batch inference."""
    raise NotImplementedError


if __name__ == "__main__":
    run()
