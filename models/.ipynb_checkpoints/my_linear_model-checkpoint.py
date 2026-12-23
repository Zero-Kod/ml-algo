import numpy as np
from scipy.special import expit

class LinearModel:
    """Base class for binary classification models."""
    def __init__(self, step_size=0.2, max_iter=100, eps=1e-5, verbose=False):
        self.step_size = step_size
        self.max_iter = max_iter
        self.eps = eps
        self.verbose = verbose

        self.omega = None
        self.intercept = None

    
    def validate_data(X, y):
        """Validate feature matrix and binary labels."""

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.ndim != 2:
            raise ValueError("X must be a 2D feature matrix.")

        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have the same number of examples.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X contains non-finite values.")

        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("Labels must be 0 or 1.")

        return X, y

    def fit(self, X, y):
        """Fit the model. Implemented by subclasses."""
        raise NotImplementedError

    def predict_prob(self, X):
        """Return P(y=1 | x). Implemented by subclasses."""
        raise NotImplementedError

    def predict_class(self, X, threshold=0.5):
        """Predict binary class labels."""

        probabilities = self.predict_prob(X)
        return (probabilities >= threshold).astype(int)