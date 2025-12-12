import numpy as np

class DecisionTree:
    """CART decision tree for classification using Gini impurity."""

    def __init__(self, max_depth=8, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None
        self.n_features_ = None

    def _gini(self, y):
        classes, counts = np.unique(y, return_counts=True)
        p = counts / counts.sum()
        return 1 - np.sum(p ** 2)

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        best_gini = 1.0
        best_idx, best_thr = None, None

        for idx in range(n_features):
            thresholds = np.unique(X[:, idx])
            for thr in thresholds:
                left = X[:, idx] <= thr
                right = ~left
                if left.sum() == 0 or right.sum() == 0:
                    continue

                g_left = self._gini(y[left])
                g_right = self._gini(y[right])
                g = (left.sum() * g_left + right.sum() * g_right) / n_samples

                if g < best_gini:
                    best_gini = g
                    best_idx = idx
                    best_thr = thr

        return best_idx, best_thr, best_gini

    def _build(self, X, y, depth):
        num_samples, num_features = X.shape
        num_labels = len(np.unique(y))

        node = {}

        # stopping conditions
        if depth >= self.max_depth or num_labels == 1 or num_samples < self.min_samples_split:
            values, counts = np.unique(y, return_counts=True)
            node["type"] = "leaf"
            node["class"] = values[np.argmax(counts)]
            return node

        idx, thr, _ = self._best_split(X, y)
        if idx is None:
            values, counts = np.unique(y, return_counts=True)
            node["type"] = "leaf"
            node["class"] = values[np.argmax(counts)]
            return node

        node["type"] = "node"
        node["feat_idx"] = idx
        node["threshold"] = thr

        left = X[:, idx] <= thr
        right = ~left

        node["left"] = self._build(X[left], y[left], depth + 1)
        node["right"] = self._build(X[right], y[right], depth + 1)

        return node

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y)
        self.n_features_ = X.shape[1]
        self.tree = self._build(X, y, 0)

    def _align(self, x):
        """Trim or pad feature vector to match training feature count."""
        x = np.array(x, dtype=float)

        if len(x) < self.n_features_:
            pad = np.zeros(self.n_features_ - len(x))
            x = np.concatenate([x, pad])

        elif len(x) > self.n_features_:
            x = x[:self.n_features_]

        return x

    def _predict_one(self, x, node):
        if node["type"] == "leaf":
            return node["class"]

        idx = node["feat_idx"]

        # safe guarding index
        if idx >= len(x):
            return node["left"]["class"]

        if x[idx] <= node["threshold"]:
            return self._predict_one(x, node["left"])
        else:
            return self._predict_one(x, node["right"])

    def predict(self, X):
        X = np.array(X, dtype=float)
        preds = []

        for sample in X:
            sample = self._align(sample)
            preds.append(self._predict_one(sample, self.tree))

        return np.array(preds)
