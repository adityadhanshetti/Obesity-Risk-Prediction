import numpy as np
from .tree import DecisionTree


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=8, min_samples_split=2, max_features=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.trees = []

    def _bootstrap_sample(self, X, y):
        n_samples = X.shape[0]
        idxs = np.random.choice(n_samples, size=n_samples, replace=True)
        return X[idxs], y[idxs]

    def fit(self, X, y):
        self.trees = []
        for _ in range(self.n_estimators):
            X_s, y_s = self._bootstrap_sample(np.array(X), np.array(y))
            tree = DecisionTree(max_depth=self.max_depth, min_samples_split=self.min_samples_split)
            tree.fit(X_s, y_s)
            self.trees.append(tree)

    def predict(self, X):
        # collect predictions from each tree and majority vote
        preds = np.array([tree.predict(X) for tree in self.trees])  # shape (n_trees, n_samples)
        # transpose and majority vote
        preds = preds.T
        final_preds = []
        from collections import Counter
        for row in preds:
            final_preds.append(Counter(row).most_common(1)[0][0])
        return np.array(final_preds)