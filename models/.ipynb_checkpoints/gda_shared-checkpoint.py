#!/usr/bin/env python
# coding: utf-8

# In[10]:


import numpy as np
from scipy.special import expit
import util
from models.linear_model import LinearModel
#from linear_model import LinearModel


# In[11]:


class GDAShared(LinearModel):
    """Gaussian Discriminant Analysis.

    Example usage:
        > clf = GDAShared()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def compute_sigma(self, x, y, mu0, mu1):
        mu = mu = y * mu1.T + (1 - y) * mu0.T  # (m,n)

        D = x - mu
        return D.T @ D

    def fit(self, x, y):
        """Fit a GDA model to training set given by x and y.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m, 1).

        Returns:
            theta: GDA model parameters.
        """
        m, n = x.shape

        phi = np.mean(y == 1)  # m1/m

        mu0 = x.T @ (1 - y) / np.sum(1 - y)
        mu1 = x.T @ y / np.sum(y)

        Sigma = self.compute_sigma(x, y, mu0, mu1) / m

        self.omega = np.linalg.solve(Sigma, mu1 - mu0)

        sigma_mu0 = np.linalg.solve(Sigma, mu0)
        sigma_mu1 = np.linalg.solve(Sigma, mu1)

        term0 = (mu0.T @ sigma_mu0).item()
        term1 = (mu1.T @ sigma_mu1).item()

        self.intercept = 0.5 * (term0 - term1) + np.log(phi / (1 - phi))

    def predict_prob(self, x):
        z = x @ self.omega + self.intercept
        return expit(z)

