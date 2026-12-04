"""Macro AUROC, skin-tone fairness gap and paired bootstrap."""
import numpy as np
from sklearn.metrics import roc_auc_score


def mauc(Y, P, ks=None):
    """Mean one-vs-rest AUROC over the classes in ks that have both labels present."""
    ks = range(Y.shape[1]) if ks is None else ks
    return float(np.mean([roc_auc_score(Y[:, k], P[:, k]) for k in ks if 0 < Y[:, k].sum() < len(Y)]))


def fairness_gap(Y, P, tone, min_n=30):
    """Highest minus lowest macro AUROC across skin-tone classes with at least min_n images."""
    v = [mauc(Y[tone == t], P[tone == t]) for t in np.unique(tone) if (tone == t).sum() >= min_n]
    return max(v) - min(v)


def paired_bootstrap(A, B, Y, ks, n, rng):
    """Difference mauc(A) - mauc(B) and its 2.5 / 97.5 percentiles over n resamples of rows."""
    base = mauc(Y, A, ks) - mauc(Y, B, ks)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(Y), len(Y))
        d.append(mauc(Y[i], A[i], ks) - mauc(Y[i], B[i], ks))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return base, lo, hi
