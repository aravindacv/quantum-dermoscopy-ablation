"""Geometric difference between two kernel matrices (Huang et al., Nat. Commun. 12, 2631, 2021)."""
import numpy as np


def geometric_difference(KQ, KC, lam):
    """g(K_C || K_Q) = sqrt(|| sqrt(K_Q) (K_C + lam I)^-1 sqrt(K_Q) ||_inf), both kernels scaled to trace N.

    Same computation as scripts/04_kernels.py.
    """
    N = len(KQ); KQ = KQ * N / np.trace(KQ); KC = KC * N / np.trace(KC)
    w, V = np.linalg.eigh(KQ); S = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    M = S @ np.linalg.solve(KC + lam * np.eye(N), S)
    return float(np.sqrt(np.linalg.eigvalsh((M + M.T) / 2).max()))
