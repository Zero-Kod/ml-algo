#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import util  
import numpy as np
from models.linear_model import LinearModel


# In[ ]:


class LinearRegression(LinearModel):
    """Linear regression with Gradient Descent.

    Example usage:
        > clf = LinearRegression()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def compute_correction(self, X, y):
        m = X.shape[0]

        h = X @ self.omega + self.intercept   # (m,1)                   
        dZ = h - y                            # (m,1)

        dw = X.T @ dZ / m                     # (n,1)
        db = np.sum(dZ) / m                   # scalar

        return dw, db

    def fit(self, X, y):
        """Minimize the linear regression cost with batch gradient descent.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m, 1).
        """
        m, n = X.shape

        self.omega = np.zeros((n, 1))
        self.intercept = 0.0

        n_iter = 0
        while True:
            w_old = np.copy(self.omega)
            b_old = self.intercept

            dw, db = self.compute_correction(X, y)
            self.omega = self.omega - self.step_size * dw
            self.intercept = self.intercept - self.step_size * db

            n_iter += 1
            euclidean_dist = np.sqrt(
                np.sum((self.omega - w_old) ** 2) + (self.intercept - b_old) ** 2)

            if self.verbose:
                print(f"iter {n_iter}: ||theta - theta_old|| = {euclidean_dist:.8f}")

            if euclidean_dist < self.eps:
                print("Number of Iterations required: ", n_iter)
                break

            if n_iter >= self.max_iter:
                print("Warning: hit max_iter without converging")
                break

    def predict(self, X):
        return X @ self.omega + self.intercept    

