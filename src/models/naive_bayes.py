import numpy as np

class GaussianNaiveBayes:

    def fit(self, X, y):
        X = np.array(X).astype(float)
        y = np.array(y)

        self.classes = np.unique(y)
        self.means = {}
        self.vars = {}
        self.priors = {}

        for c in self.classes:
            Xc = X[y == c]
            self.means[c] = Xc.mean(axis=0)
            self.vars[c] = Xc.var(axis=0) + 1e-9
            self.priors[c] = len(Xc) / len(X)

    def _log_likelihood(self, x, c):
        mean = self.means[c]
        var = self.vars[c]

        if len(mean) != len(x):
            mean = mean[:len(x)]
            var = var[:len(x)]

        return -0.5 * np.sum(np.log(2*np.pi*var)) - 0.5 * np.sum(((x - mean)**2) / var)

    def predict(self, X):

        preds = []
        X = np.array(X).astype(float)

        for x in X:
            posteriors = []
            for c in self.classes:
                prior = np.log(self.priors[c])
                like = self._log_likelihood(x, c)
                posteriors.append(prior + like)
            preds.append(self.classes[np.argmax(posteriors)])

        return np.array(preds)
