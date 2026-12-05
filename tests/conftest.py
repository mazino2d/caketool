import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def minimal_config_dict():
    return {"name": "demo", "task": "binary", "data": {"target": "y"}}


def make_df(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.choice(["x", "y", "z"], size=n),
        }
    )
    df["y"] = np.where(df["a"] + (df["c"] == "x") + rng.normal(scale=0.5, size=n) > 0.3, "yes", "no")
    return df


@pytest.fixture
def registered(tmp_path):
    """A model trained with threshold 0.3, registered as churn:1 and promoted to prod."""
    from caketool.core import load_config
    from caketool.modeling import Trainer
    from caketool.registry import get_registry, register_run
    from caketool.tracking import get_tracker

    store = str(tmp_path / "store")
    cfg = load_config(
        {
            "name": "churn",
            "task": "binary",
            "data": {"target": "y", "id_columns": ["id"]},
            "evaluation": {"threshold": 0.3},
            "tracking": {"uri": store},
            "registry": {"uri": store},
        }
    )
    df = make_df()
    result = Trainer(cfg).fit(df)
    registry = get_registry(cfg)
    version = register_run(result.run_id, "churn", get_tracker(cfg), registry)
    registry.promote("churn", version.version, "prod")
    return registry, result, df
