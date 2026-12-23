"""
Wang, Wu & Ma (2019), "Integrative Analysis of Cancer Omics Data for Prognosis Modeling", Genes 10(8):604.
"""

import numpy as np
from util import Muti_weight

def _split_stacked_data(X, Y, KMw):
    """
    Split stacked data into per-dataset weighted design matrices.
    X[:, 0]  : dataset label
    X[:, 1:] : predictors
    Y[:, 0]  : event indicator
    Y[:, 1]  : survival-time response
    """
    X = np.asarray(X)
    Y = np.asarray(Y, dtype=float)
    KMw = np.asarray(KMw, dtype=float).reshape(-1)

    if X.ndim != 2:
        raise ValueError("X must be a 2D array.")
    if Y.ndim != 2 or Y.shape[1] < 2:
        raise ValueError(
            "Y must be a 2D array with at least two columns: event and survival time."
        )
    if X.shape[0] != Y.shape[0]:
        raise ValueError("X and Y must have the same number of rows.")
    if KMw.shape[0] != X.shape[0]:
        raise ValueError("KMw must have the same number of elements as rows of X.")
    if X.shape[1] < 2:
        raise ValueError(
            "X must contain one dataset-label column and at least one predictor column."
        )
    if np.any(KMw < 0):
        raise ValueError("KM weights must be nonnegative.")

    dataset_id = X[:, 0]
    predictors = np.asarray(X[:, 1:], dtype=float)
    survival = np.asarray(np.log(Y[:, 1]), dtype=float).reshape(-1)

    sqrt_w = np.sqrt(KMw)

    weighted_survival = sqrt_w * survival
    weighted_predictors = sqrt_w[:, None] * predictors
    weighted_design = np.column_stack((weighted_predictors, sqrt_w))

    dataset_labels = np.unique(dataset_id)
    X_list, Y_list = [], []
    for label in dataset_labels:
        idx = dataset_id == label
        X_list.append(weighted_design[idx, :])
        Y_list.append(weighted_survival[idx])
    return X_list, Y_list, dataset_labels


def magnitude_joint(X, Y, threshold, lambda1, lambda2, gamma):
    """
    (4) Magnitude-based Pan-Cancer integration (MPC), which performs integrative
     analysis using a magnitude-based shrinkage penalty

    Parameters
    ----------
    X : ndarray, shape (N, p + 1)
        First column identifies the dataset/cancer type; remaining p columns
        are predictors.
    Y : ndarray, shape (N, 2)
        First column is the event indicator; second column is the survival-time
        response.
    threshold : float
        Set small slope estimates to zero after coordinate descent.
    lambda1 : float
        MCP sparsity tuning parameter for slope coefficients.
    lambda2 : float
        Magnitude-based cross-dataset shrinkage tuning parameter for slopes.
    gamma : float
        MCP regularization parameter.

    Returns
    -------
    beta : ndarray, shape (m, p + 1)
        Each row corresponds to one dataset (ordered by np.unique(X[:, 0])).
        beta[k, :p] are the p slope coefficients for dataset k.
        beta[k, -1] is the unpenalized intercept for dataset k.
    """
    KMw = Muti_weight(X, Y)
    X, Y, dataset_labels = _split_stacked_data(X, Y, KMw)

    m = len(X)
    if m == 0:
        raise ValueError("X must contain at least one dataset.")

    p = X[0].shape[1] - 1
    intercept_col = p

    for k in range(m):
        if X[k].ndim != 2:
            raise ValueError(f"Internal X[{k}] must be a 2D array.")
        if X[k].shape[1] != p + 1:
            raise ValueError("All datasets must have the same number of predictors.")
        if X[k].shape[0] != Y[k].shape[0]:
            raise ValueError(
                f"Dataset {dataset_labels[k]} has incompatible X and Y sample sizes."
            )

    S = np.empty((p, m), dtype=float)
    for k in range(m):
        x, y = X[k][:, :p], Y[k]
        x_centered, y_centered = x - np.mean(x, axis=0), y - np.mean(y)

        numerator = x_centered.T @ y_centered
        denominator = np.sqrt(np.sum(x_centered ** 2, axis=0) * np.sum(y_centered ** 2))

        corr = np.full(p, np.nan, dtype=float)
        valid = denominator != 0
        corr[valid] = numerator[valid] / denominator[valid]
        S[:, k] = np.sign(corr)

    beta = np.zeros((m, p + 1), dtype=float)
    it, eps = 0, 10.0
    while (it <= 200) and (eps > 1e-3):
        it += 1
        Lold = beta.copy()
        for k in range(m):
            x, y = X[k], Y[k]
            n = x.shape[0]
            res_l = y - x @ beta[k, :]

            # Intercept update
            res_l = res_l + x[:, intercept_col] * beta[k, intercept_col]
            a0 = np.dot(res_l, x[:, intercept_col]) / n
            b0 = np.dot(x[:, intercept_col], x[:, intercept_col]) / n
            beta[k, intercept_col] = a0 / b0 if b0 > 0 else 0.0
            res_l = res_l - x[:, intercept_col] * beta[k, intercept_col]

            # Penalized slope-coordinate updates.
            for l in range(p):
                res_l = res_l + x[:, l] * beta[k, l]
                b3, b4 = 0.0, 0.0
                for r in range(m):
                    if r != k:
                        s_lk, s_lr = np.sign(S[l, k]), np.sign(S[l, r])
                        if np.isfinite(s_lk) and np.isfinite(s_lr) and (s_lk == s_lr):
                            b3 += beta[r, l]
                            b4 += 1
                a = np.dot(res_l, x[:, l]) / n + 2.0 * lambda2 * b3
                b = (np.dot(x[:, l], x[:, l]) / n + lambda2 * (m - 1 + b4))
                temp = a / b
                if abs(temp) > gamma * lambda1:
                    beta[k, l] = temp
                else:
                    if abs(a) > lambda1:
                        beta[k, l] = (a - np.sign(a) * lambda1) / (b - 1.0 / gamma)
                    else:
                        beta[k, l] = 0.0
                res_l = res_l - x[:, l] * beta[k, l]
        eps = np.sum(np.abs(Lold - beta))
    beta[:, :-1][abs(beta[:, :-1]) < threshold] = 0
    return beta
