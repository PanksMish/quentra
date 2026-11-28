"""Output container. Do not modify."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Model:
    h: np.ndarray      # (n,)   linear coefficients, binary variables x in {0,1}
    J: np.ndarray      # (n,n)  symmetric, zero diagonal; pair {a,b} contributes J[a,b]*x_a*x_b
    e0: float          # constant term
    kappa: float       # leave 0.0
    lam: float         # one-hot penalty weight you used
    sizes: list        # block sizes (instance.sizes)
    def E(self, X):
        X = np.atleast_2d(X)
        return X @ self.h + 0.5 * np.einsum("ij,ij->i", X @ self.J, X) + self.e0
