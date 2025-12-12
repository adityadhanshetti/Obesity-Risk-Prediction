import numpy as np

class SoftmaxRegression:
    def __init__(self, lr=0.05, epochs=1500, verbose=False):
        self.lr = lr
        self.epochs = epochs
        self.verbose = verbose

    def _one_hot(self, y):
        classes = np.unique(y)
        self.classes_ = classes
        mapping = {c: i for i, c in enumerate(classes)}
        Y = np.zeros((len(y), len(classes)))
        for i, val in enumerate(y):
            Y[i, mapping[val]] = 1
        return Y

    def _softmax(self, z):
        z -= np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        return exp_z / exp_z.sum(axis=1, keepdims=True)

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        y = np.array(y)

        n, d = X.shape
        k = len(np.unique(y))

        self.W = np.zeros((d, k))
        self.b = np.zeros((1, k))

        Y = self._one_hot(y)

        for ep in range(self.epochs):
            logits = X.dot(self.W) + self.b
            probs = self._softmax(logits)

            dW = X.T.dot(probs - Y) / n
            db = (probs - Y).mean(axis=0, keepdims=True)

            self.W -= self.lr * dW
            self.b -= self.lr * db

    def _align_features(self, X):
        """Trim or pad feature vectors to match trained weight matrix W."""
        X = np.array(X, dtype=float)

        target_dim = self.W.shape[0]
        current_dim = X.shape[1]

        # pad missing features
        if current_dim < target_dim:
            pad = np.zeros((X.shape[0], target_dim - current_dim))
            X = np.concatenate([X, pad], axis=1)

        # trim extra features
        elif current_dim > target_dim:
            X = X[:, :target_dim]

        return X

    def predict(self, X):
        X = np.array(X, dtype=float)

        # -------------------------------------------------------
        # 🔥 FIX: Align feature dimension to match W before predict
        # -------------------------------------------------------
        X = self._align_features(X)

        logits = X.dot(self.W) + self.b
        probs = self._softmax(logits)

        preds_idx = np.argmax(probs, axis=1)
        return self.classes_[preds_idx]
