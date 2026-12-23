#!/usr/bin/env python 
# -*- coding: utf-8 -*-
"""
Created on 2026/12/15 19:16
@Author  : Tengdi Zheng
@File    : criteria.py
"""

import numpy as np

class Criteria():
    def __init__(
            self,
            MAB = None,
            MSE = None,
            TP = None,
            Total = None,
    ):
        """
        Evaluation criteria for coefficient estimation and variable selection.
        Coefficient matrices are organized by dataset (rows) and covariate
        (columns); the true matrix includes the intercept as its last column.
        :param MAB: mean absolute error
        :param MSE: mean squared error
        :param TP: true positives
        :param Total: model size
        """
        self.MAB = MAB
        self.MSE = MSE
        self.TP = TP
        self.Total = Total

    def MAB_process(self, estimator, intercept, true):
        """
        Calculate mean absolute error (MAE).
        The error is averaged over all coefficient and intercept entries.

        Parameters
        ----------
        estimator : ndarray of shape (M, p)
            Estimated regression coefficients.

        intercept : ndarray
            Estimated dataset-specific intercepts.

        true : ndarray of shape (M, p + 1)
            True coefficients, with intercepts in the final column.

        Returns
        -------
        :returns:  the MAB loss
        """
        # Include the intercept when evaluating coefficient estimation.
        estimator = np.hstack((estimator, intercept.reshape(-1,1)))
        return np.mean(np.abs(estimator - true))

    def MSE_process(self, estimator, intercept, true):
        """
        Calculate mean squared error over all coefficient and intercept entries.

        Parameters
        ----------
        estimator : ndarray of shape (M, p)
            Estimated regression coefficients.

        intercept : ndarray
            Estimated dataset-specific intercepts.

        true : ndarray of shape (M, p + 1)
            True coefficients, with intercepts in the final column.

        Returns
        -------
        :returns:  the MSE loss
        """
        estimator = np.hstack((estimator, intercept.reshape(-1, 1)))
        return np.mean((estimator - true) ** 2)

    def TP_process(self, estimator, beta):
        """
        Count true-positive dataset–covariate entries (excluding intercepts).

        Parameters
        ----------
        estimator : ndarray of shape (M, p)
            Estimated regression coefficients.

        beta : ndarray of shape (M, p + 1)
            True coefficients; the last column is excluded for selection.

        Returns
        -------
        :returns:  the TP result
        """
        return ((beta[:,:-1] != 0) & (estimator != 0)).sum()

    def Total_process(self, estimator):
        """
        Count selected dataset–covariate entries (model size, excluding intercepts).

        Parameters
        ----------
        estimator : ndarray of shape (M, p)
            Estimated regression coefficients.

        Returns
        -------
        :returns:  the MS result
        """
        return (estimator != 0).sum()

    def estimation_process(self, estimator, intercept, true):
        """
        Evaluation of coefficient estimation results.

        Parameters
        ----------
        estimator : ndarray of shape (M, p)
            Estimated regression coefficients.

        intercept : ndarray
            Estimated dataset-specific intercepts.

        true : ndarray of shape (M, p + 1)
            True coefficients, with intercepts in the final column.

        Returns
        -------
        :returns:  [MAE, MSE]
        """
        mab = self.MAB_process(estimator, intercept, true)
        mse = self.MSE_process(estimator, intercept, true)
        return [mab, mse]

    def selection_process(self, estimator, beta):
        """
        Evaluation of variable selection results.

        Parameters
        ----------
        estimator : ndarray of shape (M, p)
            Estimated regression coefficients.

        beta : ndarray of shape (M, p + 1)
            True coefficients; the last column is excluded for selection.

        Returns
        -------
        :returns:  [TP, MS]
        """
        tp = self.TP_process(estimator, beta)
        total = self.Total_process(estimator)
        return [tp, total]



