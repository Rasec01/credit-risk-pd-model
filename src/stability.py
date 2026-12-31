"""
How much do the results depend on one random split?

`repeated_splits` refits both models on several random development/test splits.
`bootstrap_gini` resamples one test sample to give a range for each Gini and for
the difference between the two models.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.challenger import train_challenger
from src.data import split_data
from src.scorecard import Scorecard


def gini(y, p) -> float:
    return 2 * roc_auc_score(y, p) - 1


def repeated_splits(df: pd.DataFrame, n_splits: int = 20, first_seed: int = 42, **card_kwargs) -> pd.DataFrame:
    """Test-sample Gini of the scorecard and the challenger, one row per split."""
    rows = []
    for seed in range(first_seed, first_seed + n_splits):
        X_dev, X_test, y_dev, y_test = split_data(df, seed=seed)
        card = Scorecard(**card_kwargs).fit(X_dev, y_dev)
        chal = train_challenger(X_dev, y_dev)
        rows.append({"seed": seed, "scorecard": gini(y_test, card.predict_pd(X_test)),
                     "challenger": gini(y_test, chal.predict_proba(X_test)[:, 1]),
                     "variables": len(card.features_)})
    return pd.DataFrame(rows).set_index("seed")


def bootstrap_gini(y, pd_card, pd_chal, n: int = 2000, seed: int = 0) -> dict:
    """95% ranges from resampling the test firms; the same firms are drawn for both models."""
    rng = np.random.default_rng(seed)
    y, pd_card, pd_chal = map(np.asarray, (y, pd_card, pd_chal))
    draws = []
    while len(draws) < n:
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            draws.append((gini(y[i], pd_card[i]), gini(y[i], pd_chal[i])))
    d = np.array(draws)
    q = lambda v: tuple(float(z) for z in np.percentile(v, [2.5, 97.5]))
    return {"scorecard": q(d[:, 0]), "challenger": q(d[:, 1]), "difference": q(d[:, 1] - d[:, 0])}
