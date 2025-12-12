import numpy as np
from collections import Counter

class KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X = np.array(X, dtype=float)
        self.y = np.array(y)

    def _align(self, x):
        """Trim or pad features to match training features."""
        if len(x) < self.X.shape[1]:
            # pad with zeros
            pad = np.zeros(self.X.shape[1] - len(x))
            x = np.concatenate([x, pad])
        elif len(x) > self.X.shape[1]:
            # trim extra values
            x = x[:self.X.shape[1]]
        return x

    def predict_one(self, x):
        x = np.array(x, dtype=float)
        x = self._align(x)

        dists = np.sqrt(((self.X - x) ** 2).sum(axis=1))

        k_idx = np.argsort(dists)[:self.k]
        k_labels = self.y[k_idx]
        return Counter(k_labels).most_common(1)[0][0]

    def predict(self, X):
        return np.array([self.predict_one(x) for x in X])
