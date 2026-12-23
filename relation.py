#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Created on 2026/12/15 20:11
@Author  : Tengdi Zheng
@File    : relation.py
"""

import numpy as np
import pandas as pd
from util import AR, AL, GWAL, Kaplan_Meier_weight, add_intercept, split_normalize_data, e
import warnings
warnings.filterwarnings("ignore")

def Training_model(model, X_train, y_train, threshold):
    """
    Fit the named baseline model.

    Parameter
    ----------------
    model : selected model.

    X_train : ndarray of shape (n_train_samples, p)
        Numeric covariates without the dataset label or intercept.

    y_train : ndarray of shape (n_train_samples, 2)
        Event indicators followed by survival times.

    threshold : a const
        A compressibility factor.

    Returns
    ---------------
    :returns: ndarray of shape (p + 1,)
        Coefficients followed by the intercept.
    """
    coef, intercept = eval(model)(X_train, y_train, threshold)
    W = np.hstack((coef, intercept))
    return W

def w_mse(y_true, y_pred, event_observed):
    """
    Calculate the KM-weighted mean squared prediction loss.

    Parameter
    ----------------
    y_true : ndarray of shape (n_test_samples, )
        Observed response on the scale used for evaluation.

    y_pred : ndarray of shape (n_test_samples, )
        Predicted response on the same scale as y_true.

    event_observed : ndarray of shape (n_test_samples, )
        The event indicator.

    Returns
    ---------------
    :returns: a const
        The weighted prediction loss.
    """
    KMw = Kaplan_Meier_weight(event_observed)
    KMw = KMw * (y_true.shape[0] / np.sum(KMw))
    squared_errors = (y_true - y_pred) ** 2
    w_mse = np.mean(KMw * squared_errors)
    return w_mse

def Relationship_matrix(data, alpha=1, theta=0.3, threshold=0.001):
    """
    Calculate symmetric inter-dataset relationships using cross-prediction.

    Parameter
    ----------------
    data : pandas.DataFrame of shape (n_samples, p + 3)
        Columns: dataset label, p common covariates, event indicator, time.
        The label column must be named dataset.

    alpha : a const
        Scaling parameter.

    theta : a const
        Parameter for off-diagonal normalization and truncation of weak relationships.

    threshold : a const
        Small threshold to truncate small coefficient estimate.

    Returns
    ---------------
    :returns: pandas.DataFrame of shape (M, M)
        Normalized and truncated relationships, with dataset names as labels.
    """
    loss = {}
    for label, data_group in data.groupby(by='dataset'):
        loss[label] = []
        data_group = data_group.reset_index(drop=True)
        train_set, _ = split_normalize_data(data_group, test_size=0.25, random_state=42)
        X_train, y_train = train_set[:, 1:-2].astype(np.float64), train_set[:, -2:].astype(np.float64),
        W = Training_model('AL', X_train, y_train, threshold)
        for label2, data_group2 in data.groupby(by='dataset'):
            data_group2 = data_group2.reset_index(drop=True)
            _, test_set = split_normalize_data(data_group2, test_size=0.25, random_state=42)
            X_test, y_test = test_set[:, 1:-2].astype(np.float64), test_set[:, -2:].astype(np.float64)
            log_y_predict = add_intercept(X_test) @ W
            loss[label].append(w_mse(np.log(y_test[:, 1]), log_y_predict, y_test[:, 0]))

    loss_matrix, rel_matrix = np.identity(len(loss)), np.identity(len(loss))
    row = 0
    for label, data_group in data.groupby(by='dataset'):
        loss_matrix[row, :] = np.array(loss[label])
        row += 1

    for i in range(len(loss)):
        for j in range(len(loss)):
            if i != j:
                rel_matrix[i, j] = e(((loss_matrix[j, i] - loss_matrix[i, i]) / loss_matrix[i, i]) +
                                     ((loss_matrix[i, j] - loss_matrix[j, j]) / loss_matrix[j, j]), alpha)

    np.fill_diagonal(rel_matrix, 0)
    rel_matrix = rel_matrix / (rel_matrix.max() * (1 + theta))
    rel_matrix = np.where(rel_matrix < theta, 0, rel_matrix)
    rel_matrix = pd.DataFrame(rel_matrix, columns=np.unique(data[['dataset']]),
                 index=np.unique(data[['dataset']]))
    return rel_matrix
