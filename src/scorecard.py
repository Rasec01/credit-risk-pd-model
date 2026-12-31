"""
Logistic-regression scorecard, built the way credit-risk teams build them:

1. Bin each ratio into a few ranges (quantiles of the development sample;
   missing values get their own bin). Neighbouring ranges are merged until the
   default rate only rises or only falls along the ratio.
2. Replace each bin by its weight of evidence: WoE = ln(% of non-defaults / % of defaults).
   High WoE = safer than average, low WoE = riskier.
3. Keep ratios with enough information value (IV) and drop near-duplicates.
4. Fit a logistic regression on the WoE values. Drop any ratio with the wrong
   sign, or one that moves the score by fewer than `min_points` points.
5. Turn the model into points: 600 points at odds of 50:1, and 20 more
   points every time the odds of not defaulting double.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

MISSING = "missing"


class WoEBinner:
    def __init__(self, n_bins: int = 5, smoothing: float = 0.5, monotonic: bool = True):
        self.n_bins = n_bins
        self.smoothing = smoothing  # avoids ln(0) when a bin has no defaults
        self.monotonic = monotonic

    @staticmethod
    def _merge(x: pd.Series, y: pd.Series, edges: np.ndarray) -> np.ndarray:
        """
        Merge neighbouring ranges until the default rate moves in one direction only.
        The direction is the sign of the rank correlation between the ratio and default;
        among the pairs that break it, the two most similar ranges are merged first.
        """
        known = x.notna()
        x, y = x[known], y[known]
        direction = 1 if x.corr(y, method="spearman") >= 0 else -1
        while len(edges) > 3:
            rate = y.groupby(pd.cut(x, edges, right=True), observed=False).mean().to_numpy()
            steps = np.diff(rate) * direction
            wrong = np.flatnonzero(steps < 0)
            if len(wrong) == 0:
                break
            pair = wrong[np.argmin(np.abs(steps[wrong]))]
            edges = np.delete(edges, pair + 1)
        return edges

    def fit(self, X: pd.DataFrame, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.edges_, self.woe_, rows = {}, {}, []
        for col in X.columns:
            x = X[col]
            q = np.unique(np.nanquantile(x, np.linspace(0, 1, self.n_bins + 1)))
            if len(q) < 3:  # fewer than two distinct bins: nothing to learn
                continue
            edges = np.concatenate([[-np.inf], q[1:-1], [np.inf]])
            if self.monotonic:
                edges = self._merge(x, y, edges)
            bins = self._assign(x, edges)
            table = pd.DataFrame({"bin": bins, "bad": y}).groupby("bin")["bad"].agg(["sum", "count"])
            bad = table["sum"] + self.smoothing
            good = table["count"] - table["sum"] + self.smoothing
            dist_bad, dist_good = bad / bad.sum(), good / good.sum()
            woe = np.log(dist_good / dist_bad)
            iv = float(((dist_good - dist_bad) * woe).sum())
            self.edges_[col], self.woe_[col] = edges, woe.to_dict()
            rows.append({"feature": col, "iv": iv, "bins": len(table)})
        self.iv_ = pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)
        return self

    @staticmethod
    def _assign(x: pd.Series, edges) -> pd.Series:
        labels = pd.cut(x, edges, right=True).astype(str)
        return labels.where(x.notna(), MISSING)

    def transform(self, X: pd.DataFrame, features=None) -> pd.DataFrame:
        out = {}
        for col in features or list(self.edges_):
            bins = self._assign(X[col], self.edges_[col])
            # A bin never seen in development (e.g. missing) gets WoE 0, i.e. average risk
            out[col] = bins.map(self.woe_[col]).fillna(0.0).astype(float)
        return pd.DataFrame(out, index=X.index)


def select_features(binner: WoEBinner, X_woe: pd.DataFrame, min_iv=0.1, max_corr=0.7, max_features=10):
    """Highest-IV first; skip a ratio if it is too correlated with one already chosen."""
    chosen = []
    for col in binner.iv_.loc[binner.iv_["iv"] >= min_iv, "feature"]:
        if all(abs(X_woe[col].corr(X_woe[c])) <= max_corr for c in chosen):
            chosen.append(col)
        if len(chosen) == max_features:
            break
    return chosen


class Scorecard:
    def __init__(self, n_bins=5, min_iv=0.1, max_corr=0.7, max_features=10,
                 base_score=600, base_odds=50, pdo=20, monotonic=True, min_points=5):
        self.binner = WoEBinner(n_bins, monotonic=monotonic)
        self.min_points = min_points
        self.min_iv, self.max_corr, self.max_features = min_iv, max_corr, max_features
        self.factor = pdo / np.log(2)
        self.offset = base_score - self.factor * np.log(base_odds)

    def fit(self, X: pd.DataFrame, y):
        self.binner.fit(X, y)
        X_woe = self.binner.transform(X)
        self.features_ = select_features(self.binner, X_woe, self.min_iv, self.max_corr, self.max_features)
        if not self.features_:
            raise ValueError("No ratio reaches the minimum information value.")
        # A scorecard variable must push the score the right way: higher WoE (safer bin) has to lower
        # the PD. A positive coefficient means the ratio is mostly repeating information already carried
        # by a correlated variable, so it is dropped and the model refitted until every sign is right.
        # Once the signs are right, a variable whose best and worst bin are fewer than `min_points`
        # points apart goes too: it adds work for the credit officer and almost nothing to the score.
        self.dropped_, self.weak_ = [], []
        while True:
            self.model_ = LogisticRegression(max_iter=1000).fit(X_woe[self.features_], y)
            coef = self.model_.coef_[0]
            if len(self.features_) == 1:
                return self
            if coef.max() > 0:
                self.dropped_.append(self.features_.pop(int(coef.argmax())))
                continue
            spread = self._points_range()
            if spread.min() >= self.min_points:
                return self
            self.weak_.append(self.features_.pop(int(spread.argmin())))

    def _points_range(self) -> np.ndarray:
        """Points between the best and the worst bin of each variable."""
        width = [np.ptp(list(self.binner.woe_[f].values())) for f in self.features_]
        return self.factor * np.abs(self.model_.coef_[0]) * np.array(width)

    def predict_pd(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(self.binner.transform(X, self.features_))[:, 1]

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Points: higher = safer. ln(odds of not defaulting) is minus the model's logit."""
        logit = self.model_.decision_function(self.binner.transform(X, self.features_))
        return self.offset - self.factor * logit

    def points_table(self) -> pd.DataFrame:
        """Points per bin, so a credit officer can add up a firm's score by hand."""
        n = len(self.features_)
        a = self.model_.intercept_[0]
        rows = []
        for col, b in zip(self.features_, self.model_.coef_[0]):
            for bin_label, woe in self.binner.woe_[col].items():
                pts = self.offset / n - self.factor * (b * woe + a / n)
                rows.append({"feature": col, "bin": bin_label, "woe": round(woe, 3), "points": round(pts)})
        return pd.DataFrame(rows)

    def coefficients(self) -> pd.DataFrame:
        iv = self.binner.iv_.set_index("feature")["iv"]
        return pd.DataFrame({"feature": self.features_, "coefficient": self.model_.coef_[0],
                             "iv": [iv[f] for f in self.features_],
                             "points_range": self._points_range().round(0).astype(int)})
