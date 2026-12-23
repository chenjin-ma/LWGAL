#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Created on 2026/12/15 20:11
@Author  : Tengdi Zheng
@File    : util.py
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit, KFold
from lifelines.utils import concordance_index
import math

def add_intercept(X):
    """
    Append a column of ones for the intercept to the numeric covariate matrix.

    Parameters
    ----------
     X : ndarray of (n_samples, n_features)
            Data.

    Returns
    -------
    :returns:  ndarray of (n_samples, n_features + 1)
            [X, X_0]
    """
    return np.c_[X, np.ones(len(X))]

def Kernel(distance_matrix, gwr_bw, dataset, kernel):
    """
    Convert dataset distances to kernel weights.

    Parameters
    ----------
    distance_matrix : ndarray of shape (n_datasets, n_datasets)
        The distance between datasets.

    gwr_bw : a constant
        Bandwidth.

    dataset : a string list
        The name of datasets.

    kernel : a string
        Specify different kernel functions ('threshold', 'bi-square', 'gaussian', 'exponential').

    Returns
    -------
    :returns: pandas.DataFrame of shape (n_datasets, n_datasets)
            Dataset-level weight matrix as a labeled pandas.DataFrame.
    """
    aerfa = np.ones_like(distance_matrix)
    for i in range(distance_matrix.shape[0]):
        for j in range(distance_matrix.shape[0]):
            if i == j:
                continue
            elif distance_matrix[i][j] > gwr_bw:
                aerfa[i][j] = 0
            else:
                if kernel == 'threshold': aerfa[i][j] = distance_matrix[i][j]
                if kernel == 'bi-square': aerfa[i][j] = pow(1 - pow((distance_matrix[i][j] / gwr_bw), 2), 2)
                if kernel == 'gaussian': aerfa[i][j] = np.exp(-0.5 * pow((distance_matrix[i][j] / gwr_bw), 2))
                if kernel == 'exponential': aerfa[i][j] = np.exp(-distance_matrix[i][j] / gwr_bw)
    return pd.DataFrame(aerfa, columns=dataset,
                 index=dataset)

def Kaplan_Meier_weight(OS):
    """
    Calculate Kaplan–Meier weights for a single dataset.

    Parameter
    ----------------
    OS : ndarray of shape (n_m_samples,)
        Ordered event indicators.

    Returns
    ---------------
    :returns: ndarray of shape (n_m_samples,)
        Kaplan–Meier weights.
    """
    n, delta, KMw, cp = OS.shape[0], np.array(OS), np.ones(OS.shape[0]), np.ones(OS.shape[0])
    KMw[0], cp[0] = delta[0] / n, ((n-1)/n)**delta[0]
    for i in range(1, n): KMw[i], cp[i] = delta[i] * cp[i-1] / (n - i), cp[i-1] * ((n-i-1)/(n-i))**delta[i]
    return KMw

def Muti_weight(X, y):
    """
    Compute dataset-specific Kaplan–Meier (KM) weights.

    Parameter
    ----------------
    X : ndarray of shape (n_samples, n_features + 1 (dataset label))
        Data.

    y : ndarray of shape (n_samples, 2)  # event indicator, survival time
        Target.

    Returns
    ---------------
    :returns: ndarray of shape (n_samples,)
        KM weight for each input observation.
    """
    weight = np.ones_like(y[:,0])
    cancer_name = np.unique(X[:, 0])
    for name in cancer_name:
        index = X[:, 0] == name
        delta = y[index, 0]
        KMw = Kaplan_Meier_weight(delta)
        KMw = KMw * (X.shape[0] / np.sum(KMw))
        weight[index] = KMw
    return weight

def AR(X, y):
    """
    (1) The implementation of the AFT-Ridge (AR) model.

    Parameter
    ----------------
    X : ndarray of shape (n_m_samples, p)
        Numeric covariates without the dataset label or intercept.

    y : ndarray of shape (n_m_samples, 2)
        Event indicators followed by positive survival times.

    Returns
    ---------------
    :returns: tuple (coef, intercept)
        coef has shape (p,); intercept is a scalar.
        The coefficient estimation results of AR.
    """
    X_Ridge = X.astype(np.float64)
    y_Ridge = np.log(y[:, 1])
    delta = y[:, 0]
    KMw = Kaplan_Meier_weight(delta)
    KMw = KMw * (X.shape[0] / np.sum(KMw))
    index = np.where(KMw != 0)
    X_Ridge, y_Ridge, KMw = X_Ridge[index], y_Ridge[index], KMw[index]
    alphas_range = np.logspace(-4, 1, 200, base=10)
    estimator = RidgeCV(alphas=alphas_range, cv=5, fit_intercept=True)
    beta = estimator.fit(X_Ridge, y_Ridge, sample_weight=KMw)
    return beta.coef_, beta.intercept_

def AL(X, y, threshold):
    """
    (2) The implementation of the AFT-Lasso (AL) model.

    Parameter
    ----------------
    X : ndarray of shape (n_m_samples, p)
        Numeric covariates without the dataset label or intercept.

    y : ndarray of shape (n_m_samples, 2)
        Event indicators followed by positive survival times.
        
    threshold: a const
        A compressibility factor.

    Returns
    ---------------
    :returns: tuple (coef, intercept)
        coef has shape (p,); intercept is a scalar.
        The coefficient estimation results of AL.
    """
    X_Lasso = X.astype(np.float64)
    y_Lasso = np.log(y[:, 1])
    delta = y[:, 0]
    KMw = Kaplan_Meier_weight(delta)
    KMw = KMw * (X.shape[0] / np.sum(KMw))
    index = np.where(KMw != 0)
    X_Lasso, y_Lasso, KMw = X_Lasso[index], y_Lasso[index], KMw[index]
    alphas_range = np.logspace(-4, 1, 200, base=10)
    estimator = LassoCV(alphas=alphas_range, cv=5, max_iter=1000, fit_intercept=True)
    beta = estimator.fit(X_Lasso, y_Lasso, sample_weight=KMw)
    beta.coef_[abs(beta.coef_) < threshold] = 0
    return beta.coef_, beta.intercept_


def GWAL(X, y, aerfa, threshold):
    """
    (5) The implementation of the Geographically weighted AFT-Lasso (GWAL),
    which extends the geographically weighted AFT (GWAFT) model (GWAFT; Cai et al., 2024)
     by incorporating an l1 penalty to facilitate variable selection.

    Parameter
    ----------------
    X : ndarray of shape (n_samples, p + 1)
        Dataset label followed by p numeric covariates.

    y : ndarray of shape (n_samples, 2)
        Event indicators followed by positive survival times.
    
    aerfa : pandas.Series of length M
        One target column of the kernel weight matrix, indexed by source dataset.

    threshold : a const
        A compressibility factor.

    Returns
    ---------------
    :returns: tuple (coef, intercept)
        coef has shape (p,); intercept is a scalar.
        The coefficient estimation results of GWAL.
    """
    KMw = Muti_weight(X, y)
    X, wt = X, []
    for i in range(len(X)):
        for j in range(len(aerfa)):
            if X[i][0] == aerfa.index[j]:
                wt.append(aerfa[aerfa.index[j]])
    X_Lasso = X[:, 1:].astype(np.float64)
    y_Lasso = np.log(y[:, 1])
    w = np.array(wt * KMw)
    index = np.where(w != 0)
    X_Lasso, y_Lasso, w = X_Lasso[index], y_Lasso[index], w[index]
    alphas_range = np.logspace(-4, 1, 200, base=10)
    estimator = LassoCV(alphas=alphas_range, cv=5, max_iter=1000, fit_intercept=True)
    beta = estimator.fit(X_Lasso, y_Lasso, sample_weight=w)
    beta.coef_[abs(beta.coef_) < threshold] = 0
    return beta.coef_, beta.intercept_

def gwal_bw_cv(bw, X_train, y_train, threshold, dataset, n_fold, random_state, relationship_matrix):
    """
    Select GWAL bandwidth.

    Parameters
    ----------
    bw : candidate values of the kernel bandwidth h.

    X_train : outer training design matrix, with dataset labels in the first column and covariates
        in the remaining columns.

    y_train : outer training response matrix, containing event indicators and observed survival
        times, respectively.

    threshold : coefficient threshold below which absolute coefficient estimates are set to zero.

    dataset : list of dataset names in the order used for model fitting and evaluation.

    n_fold : number of cross-validation folds.

    random_state : the random seed for cross-validation.

    relationship_matrix : inter-dataset relationship matrix.

    Returns
    -------
    :returns: the index of the bandwidth in bw that maximizes the mean C-index across
        cross-validation folds and datasets.
    """
    scores = np.zeros(len(bw))
    distance_matrix = 1 - np.array(relationship_matrix)
    kfolder = KFold(n_splits=n_fold, shuffle=True, random_state=42 + random_state)
    for i, gwr_bw in enumerate(bw):
        C_index_GWAL = np.zeros((n_fold, len(dataset)))
        Aerfa = Kernel(distance_matrix, gwr_bw, dataset, 'bi-square')
        for fold, (train_index, test_index) in enumerate(kfolder.split(X_train, y_train)):
            X_train_x, X_test_c = X_train[train_index], X_train[test_index]
            y_train_x, y_test_c = y_train[train_index], y_train[test_index]
            for loc in range(len(dataset)):
                aerfa = Aerfa.iloc[:, loc]
                XX_test = X_test_c[X_test_c[:, 0] == dataset[loc], 1:].astype(np.float64)
                yy_test = y_test_c[X_test_c[:, 0] == dataset[loc]]
                if len(XX_test) == 0:
                    continue
                coef, intercept = GWAL(X_train_x, y_train_x, aerfa, threshold)
                W = np.hstack((coef, intercept))
                y_GWAL = np.exp(add_intercept(XX_test) @ W)
                C_index_GWAL[fold, loc] = concordance_index(
                    yy_test[:, 1], y_GWAL, event_observed=yy_test[:, 0])
        scores[i] = np.average(C_index_GWAL)
    return int(np.argmax(scores))


def joint_two_param_cv(model_func, first_params, second_params, fixed_third,
                       X_train, y_train, threshold, dataset, n_fold, random_state):
    """
    Select the joint model's first two tuning parameters using training-only CV.

    Parameters
    ----------
    model_func : joint model fitting function (magnitude_joint for MPC), returning
        dataset-specific coefficient estimates with the intercept in the last column.

    first_params : candidate values of the first tuning parameter (lambda1, controlling sparsity
        for MPC).

    second_params : candidate values of the second tuning parameter (lambda2, controlling
        magnitude-based shrinkage across datasets for MPC).

    fixed_third : fixed value of the third tuning parameter (gamma, the MCP shape parameter for
        MPC).

    X_train : outer training design matrix, with dataset labels in the first column and covariates
        in the remaining columns.

    y_train : outer training response matrix, containing event indicators and observed survival
        times, respectively.

    threshold : coefficient threshold below which absolute coefficient estimates are set to zero.

    dataset : list of dataset names in the order used for model fitting and evaluation.

    n_fold : number of cross-validation folds.

    random_state : the random seed for cross-validation.

    Returns
    -------
    :returns: a tuple containing the selected values of the first and second tuning parameters
        that maximize the mean C-index across cross-validation folds and datasets.
    """
    scores = np.zeros((len(first_params), len(second_params)))
    kfolder = KFold(n_splits=n_fold, shuffle=True, random_state=42 + random_state)
    print('MPC cross-validation')
    for i, first_param in enumerate(first_params):
        for j, second_param in enumerate(second_params):
            print('first_param=', first_param, 'second_param=', second_param)
            C_index_joint = np.zeros((n_fold, len(dataset)))
            for fold, (train_index, test_index) in enumerate(kfolder.split(X_train, y_train)):
                coef = model_func(X_train[train_index], y_train[train_index], threshold,
                                  first_param, second_param, fixed_third)
                X_test_c, y_test_c = X_train[test_index], y_train[test_index]
                for loc in range(len(dataset)):
                    XX_test = X_test_c[X_test_c[:, 0] == dataset[loc], 1:].astype(np.float64)
                    yy_test = y_test_c[X_test_c[:, 0] == dataset[loc]]
                    if len(XX_test) == 0:
                        continue
                    y_pred = np.exp(add_intercept(XX_test) @ coef[loc, :])
                    C_index_joint[fold, loc] = concordance_index(
                        yy_test[:, 1], y_pred, event_observed=yy_test[:, 0])
            scores[i, j] = np.average(C_index_joint)
    best_i, best_j = np.unravel_index(np.argmax(scores), scores.shape)
    return first_params[best_i], second_params[best_j]

def parallel_training(index, hyperparam_index, lamda, bw, alpha_value, theta_value,
                      alpha_index, theta_index, dataset, relationship_matrix,
                      X_train_o, y_train_o, threshold, n_fold, random_state, p, M):
    """
    Parallel processes during the selection of hyperparameters.

    Parameters
    ----------
    hyperparam_index : dictionary containing the indices of lambda and bandwidth.

    lamda : candidate values of the group regularization parameter lambda.

    bw : candidate values of the kernel bandwidth h.

    alpha_value : current value of the relationship scaling parameter alpha.

    theta_value : current value of the relationship scaling parameter theta.

    alpha_index : index of the current alpha value in its candidate grid.

    theta_index : index of the current theta value in its candidate grid.

    dataset : list of dataset names in the order used for model fitting and evaluation.

    relationship_matrix : inter-dataset relationship matrix for the (alpha, theta) pair,
        estimated from the complete outer training set.

    X_train_o : outer training design matrix of shape (N_train, p + 1), with dataset labels in the
        first column and covariates in the remaining columns.

    y_train_o : outer training response matrix of shape (N_train, 2), containing event indicators
        and observed survival times, respectively.

    threshold : coefficient threshold below which absolute coefficient estimates are set to zero.

    n_fold : number of cross-validation folds.

    random_state : the random seed for cross-validation.

    p : number of covariates, excluding the dataset label and intercept.

    M : number of datasets.

    Returns
    -------
    :returns: a list containing the indices of lambda, h, alpha and theta, followed by the
        fold-averaged C-index for each dataset (an array of length M).
    """
    from LWGAL import LWGAL

    i, j = hyperparam_index['lamda'], hyperparam_index['bw']
    lamd, gwr_bw = lamda[i], bw[j]
    print("lamd=", lamd, "bw=", gwr_bw, "alpha=", alpha_value, "theta=", theta_value, ",calculating...")
    C_index_LWGAL = np.zeros([n_fold, M])

    distance_matrix = 1 - np.array(relationship_matrix)

    kfolder = KFold(n_splits=n_fold, shuffle=True, random_state=42 + random_state)
    fold = 0
    for train_index, test_index in kfolder.split(X_train_o, y_train_o):
        X_train_x, X_test_c = X_train_o[train_index], X_train_o[test_index]
        y_train_x, y_test_c = y_train_o[train_index], y_train_o[test_index]
        Aerfa = Kernel(distance_matrix, gwr_bw, dataset, 'bi-square')
        subtypes_fold = pd.Series(X_train_x[:, 0]).value_counts()

        simultaneous_model = LWGAL(lamd=lamd, tol=0.01, max_iter=1000, threshold=threshold, verbose=False)
        simultaneous_model.fit(X_train_x, y_train_x, Aerfa, subtypes_fold, p, M)
        for loc in range(len(dataset)):
            XX_test, yy_test = \
                X_test_c[list((X_test_c[:, 0] == dataset[loc])), :][:, 1:].astype(np.float64), \
                    y_test_c[list((X_test_c[:, 0] == dataset[loc]))]
            if len(XX_test) == 0:
                continue

            ####################################LWGAL####################################
            y_LWGAL = simultaneous_model.predict(add_intercept(XX_test), loc, p).flatten()
            C_index_LWGAL[fold, loc] = concordance_index(yy_test[:, 1], y_LWGAL, event_observed=yy_test[:, 0])

        fold += 1
    return [i, j, alpha_index, theta_index, np.average(C_index_LWGAL, axis=0) if len(C_index_LWGAL) != 0 else 0]

def split_data(data, test_size, random_state):
    """
    Split observations by event status and standardize the two partitions.
    Fit the scaler on the training partition and apply it to both partitions.

    Parameter
    ----------------
    data : ndarray of shape (n_m_samples, n_features + 3 (dataset label, event indicator, survival time))
        Data.

    test_size : a const
        The size of test set.

    random_state : a const
        Random seed.

    Returns
    ---------------
    :returns: Data division based on survival or death.
    """
    split = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    for train_index, test_index in split.split(data, data[:, -2]):
        train_set = data[train_index].copy()
        test_set = data[test_index].copy()
    transfer = StandardScaler()
    train_x = train_set[:, 1:-2].astype(np.float64)
    test_x = test_set[:, 1:-2].astype(np.float64)
    train_set[:, 1:-2] = transfer.fit_transform(train_x)
    test_set[:, 1:-2] = transfer.transform(test_x)
    return train_set, test_set

def split_normalize_data(data, test_size, random_state):
    """
    Standardize each datasets separately.

    Parameter
    ----------------
    data : ndarray of shape (n_samples, n_features + 3 (dataset label, event indicator, survival time))
        Data.

    test_size : a const
        The size of test set.

    random_state : a const
        Random seed.

    Returns
    ---------------
    :returns: Data division based on survival or death.
    """
    subtypes = np.unique(data.iloc[:, 0])
    train, test = [], []
    for name in subtypes:
        data_subtype = data[data.iloc[:, 0] == name].reset_index(drop=True)
        train_set, test_set = split_data(np.array(data_subtype), test_size, random_state)
        train.append(train_set), test.append(test_set)
    train, test = np.concatenate(train), np.concatenate(test)
    return train[np.argsort(train[:, -1])], test[np.argsort(test[:, -1])]

def e(x, alpha):
    """
    Transform the combined relative prediction loss into a relationship measure.

    Parameter
    ----------------
    x : float
        Combined relative prediction loss.

    alpha : a const
        Scaling parameter.

    Returns
    ---------------
    :returns: float
        Unnormalized relationship measure between two datasets.
    """
    return math.exp(-alpha * x)

def save_files(data, save_name):
    """
    Save the necessary files.

    Parameter
    ----------------
    data : data

    save_name : file name

    Returns
    ---------------
    :returns:  Saved files.
    """
    pd.DataFrame(data).to_excel(save_name+'.xlsx')
