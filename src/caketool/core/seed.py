"""Global seeding for reproducible runs."""

import os
import random
import sys

import numpy as np

DEFAULT_SEED = 42


def seed_everything(seed: int = DEFAULT_SEED) -> int:
    """Seed Python, NumPy and (when already imported) PyTorch.

    ``PYTHONHASHSEED`` is set for subprocesses; it cannot change hashing in the running
    interpreter. Libraries that take their own ``random_state`` (scikit-learn, XGBoost,
    LightGBM) still need it passed explicitly; caketool does that from the run config.

    Parameters
    ----------
    seed : int
        Non-negative seed, below 2**32.

    Returns
    -------
    int
        The seed, for logging.
    """
    if not 0 <= seed < 2**32:
        raise ValueError(f"seed must be in [0, 2**32), got {seed}")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    return seed
