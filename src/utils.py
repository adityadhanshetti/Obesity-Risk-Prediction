import numpy as np


def train_test_split(X, y, test_size=0.2, random_state=None):
    if random_state is not None:
        np.random.seed(random_state)


    n = X.shape[0]
    idx = np.arange(n)
    np.random.shuffle(idx)


    split = int(n * (1 - test_size))
    train_idx = idx[:split]
    test_idx = idx[split:]


    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]




def to_numpy(df_or_arr):
    if hasattr(df_or_arr, "values"):
        return df_or_arr.values
    return _np.array(df_or_arr)