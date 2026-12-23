import numpy as np
from scipy.special import expit

class LinearModel:
    """Base class for binary classification models."""
    def __init__(self, step_size=0.2, max_iter=10000, eps=1e-5, verbose=False):
        self.step_size = step_size
        self.max_iter = max_iter
        self.eps = eps
        self.verbose = verbose

        self.omega = None
        self.intercept = None

    def validate_binary_labels(self, y):
        """Label check for logistic regression and GDA."""
        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("Labels must be 0 or 1.")
        
    def fit(self, X, y):
        """Fit the model. Implemented by subclasses."""
        raise NotImplementedError

    def predict(self, X, threshold=0.5):
        """Predict binary class labels."""
        scores = X @ self.omega + self.intercept
        probabilities = expit(scores)
        labels = probabilities >= threshold
        return labels.astype(int)