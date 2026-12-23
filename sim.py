#!/usr/bin/env python 
# -*- coding: utf-8 -*-
"""
Created on 2026/12/16 9:23
@Author  : Tengdi Zheng
@File    : sim.py
"""

from LWGAL import LWGAL
from util import (AR, AL, GWAL, Kernel, add_intercept, split_normalize_data, save_files,
                  parallel_training, gwal_bw_cv, joint_two_param_cv)
from lifelines.utils import concordance_index
from IntePanCancer import magnitude_joint
from sklearn.model_selection import ParameterGrid
from joblib import Parallel, delayed
from generated_data import simulation_data
from criteria import Criteria
from relation import Relationship_matrix
import numpy as np
import pandas as pd
import warnings
import os

'''Simulation settings: M=10, p=500, R1, AR and Gaussian noise (sigma=0.1)'''
pc, pg, indp = 5, 495, 20  # clinical covariates, genes, active genes
n, ns = 300, 60  # mean and SD of the initially drawn dataset sizes
wm, sm = 5, 5  # number of weak signal datasets and strong signal datasets
low_signal_a, low_signal_b, high_signal_a, high_signal_b = 0.03, 0.04, 0.11, 0.12  # the bounds of the uniform distribution of two signal levels
M = wm + sm  # the number of datasets
p = pc + pg  # the number of covariates
relationship_structure = 'R1'  # the structure of relationship matrix: ['R1', 'R2']
correlation_structure = 'AR'  # the structure of correlation: ['AR', 'Band']
sigma = 0.1  # standard deviation of the Gaussian noise: [0.1, 0.2, 0.3]
n_fold = 5  # cross-validation folds
repeat_number, effective_repeat = 500, 100  # random partition frequency, effective repetition
n_jobs = 20  # the number of parallel computing cores

'''Candidate grids for the tuning parameters'''
bw = np.linspace(0.05, 0.9, 5)
lamda = np.linspace(1, 10, 10)
alpha = np.array([0.5, 1.0])
theta = np.array([0.1, 0.3, 0.5])
magnitude_first_params = np.array([0.03, 0.04, 0.05, 0.06, 0.07])
magnitude_second_params = np.array([0, 0.025, 0.045, 0.065, 0.085])

''' Simulation beginning '''
C_index_Ridge, C_index_Lasso, C_index_GPAL, C_index_magnitude, C_index_GWAL, C_index_LWGAL = \
    np.zeros((effective_repeat, M)), np.zeros((effective_repeat, M)), \
    np.zeros((effective_repeat, M)), np.zeros((effective_repeat, M)), \
    np.zeros((effective_repeat, M)), np.zeros((effective_repeat, M))
coef_MAB_loss = np.zeros([6, effective_repeat])
coef_MSE_loss = np.zeros([6, effective_repeat])
TP = np.zeros([5, effective_repeat])
Model_Size = np.zeros([5, effective_repeat])
Cindex = np.zeros([6, effective_repeat])

eff = 0
for random_state in range(repeat_number):
    try:
        if eff >= effective_repeat:  # Stop when the desired number of repetitions is met
            break
        print('Simulation replicate', eff + 1, 'attempt', random_state)

        dataset = ['dataset' + str(i + 100) for i in range(1, M + 1)]
        data, beta, threshold, N_samples = simulation_data(n, ns, wm, sm, pc, pg, indp, low_signal_a, low_signal_b,
                    high_signal_a, high_signal_b, relationship_structure, correlation_structure, sigma)
        print('threshold:', threshold, 'censoring rate:', 1 - data['indicate'].mean(),
              'N_samples:', N_samples)

        output_dir = 'simulation_data/repeat_' + str(eff + 1)
        if output_dir[-1] != "/":
            output_dir += "/"
        if not os.path.isdir(output_dir):
            print("Directory doesn't exist, creating it")
            os.makedirs(output_dir, exist_ok=True)
        save_files(data, output_dir + 'sim_data'), save_files(beta, output_dir + 'beta')

        train_set, test_set = split_normalize_data(data, test_size=0.25, random_state=42 + random_state)
        X_train_o, y_train_o = np.array(train_set[:, :-2]), np.array(train_set[:, -2:]).astype('float64')
        X_test_o, y_test_o = np.array(test_set[:, :-2]), np.array(test_set[:, -2:]).astype('float64')
        subtypes = pd.Series(X_train_o[:, 0]).value_counts()

        # Joint cross-validation of lambda, h, alpha and theta.
        train_data = pd.DataFrame(np.hstack((X_train_o, y_train_o)), columns=data.columns)
        loss_par = np.zeros([len(lamda), len(bw), len(alpha), len(theta)])

        relationship_matrices = {}
        for a, alpha_value in enumerate(alpha):
            for t, theta_value in enumerate(theta):
                relationship_matrices[(a, t)] = Relationship_matrix(
                    train_data, alpha=alpha_value, theta=theta_value, threshold=threshold
                )

        model_ls = []
        param_range = {'lamda': range(len(lamda)), 'bw': range(len(bw))}
        for a, alpha_value in enumerate(alpha):
            for t, theta_value in enumerate(theta):
                param_grid = ParameterGrid(param_range)
                relationship_matrix_cv = relationship_matrices[(a, t)]
                with Parallel(n_jobs=n_jobs) as parallel:
                    pair_model_ls = parallel(delayed(parallel_training)
                                             (index, hyperparam_index, lamda, bw,
                                              alpha_value, theta_value, a, t, dataset,
                                              relationship_matrix_cv, X_train_o, y_train_o, threshold,
                                              n_fold, random_state, p, M)
                                             for index, hyperparam_index in enumerate(param_grid))
                model_ls.extend(pair_model_ls)

        for i, j, a, t, sim_loss in model_ls:
            loss_par[i, j, a, t] = np.average(sim_loss)

        sim_pair_best_score = np.zeros((len(alpha), len(theta)))
        sim_pair_best_lamda = np.zeros((len(alpha), len(theta)), dtype=int)
        sim_pair_best_bw = np.zeros((len(alpha), len(theta)), dtype=int)
        for a in range(len(alpha)):
            for t in range(len(theta)):
                local_index = np.unravel_index(
                    np.argmax(loss_par[:, :, a, t]),
                    loss_par[:, :, a, t].shape
                )
                sim_pair_best_lamda[a, t] = local_index[0]
                sim_pair_best_bw[a, t] = local_index[1]
                sim_pair_best_score[a, t] = loss_par[local_index[0], local_index[1], a, t]

        best_sim_pair = np.unravel_index(np.argmax(sim_pair_best_score), sim_pair_best_score.shape)
        best_sim_index = (
            sim_pair_best_lamda[best_sim_pair],
            sim_pair_best_bw[best_sim_pair],
            best_sim_pair[0],
            best_sim_pair[1]
        )

        best_gwal_index = gwal_bw_cv(
            bw, X_train_o, y_train_o, threshold, dataset, n_fold, random_state,
            relationship_matrices[(best_sim_index[2], best_sim_index[3])])

        best_noib_lamda_index = int(np.argmax(np.mean(loss_par[:, 0, :, :], axis=(1, 2))))

        best_magnitude_first, best_magnitude_second = joint_two_param_cv(
            magnitude_joint, magnitude_first_params, magnitude_second_params, 3,
            X_train_o, y_train_o, threshold, dataset, n_fold, random_state)

        print('***********Selected hyperparameters***********')
        print("GWAL (The best bw):", bw[best_gwal_index])
        print("MPC (The best first parameter):", best_magnitude_first)
        print("MPC (The second parameter):", best_magnitude_second)
        print("GPAL (The best lamda):", lamda[best_noib_lamda_index],
              "(fixed bw):", bw[0])
        print("Proposed (The best lamda):", lamda[best_sim_index[0]],
              "(The best bw):", bw[best_sim_index[1]], "(The best alpha):", alpha[best_sim_index[2]],
              "(The best theta):", theta[best_sim_index[3]])

        print('***********Testing using the complete training set***********')
        aft_ridge_coef_loss, aft_lasso_coef_loss, aft_weight_lasso_coef_loss, sim_noib_coef_loss, \
            sim_coef_loss, magnitude_coef_loss = [], [], [], [], [], []
        aft_ridge_coef, aft_lasso_coef, aft_weight_lasso_coef = [], [], []
        aft_lasso_select, aft_weight_lasso_select, sim_noib_select, sim_select, magnitude_select = [], [], [], [], []
        aft_ridge_intercept, aft_lasso_intercept, aft_weight_lasso_intercept = [], [], []

        ########################Proposed (LWGAL)#############################
        relationship_matrix = relationship_matrices[(best_sim_index[2], best_sim_index[3])]
        save_files(relationship_matrix, output_dir + 'rel_matrix')
        distance_matrix = 1 - np.array(relationship_matrix)
        gwr_bw = bw[best_sim_index[1]]
        Aerfa = Kernel(distance_matrix, gwr_bw, dataset, 'bi-square')
        simultaneous_model = LWGAL(lamd=lamda[best_sim_index[0]], tol=0.01, max_iter=1000, threshold=threshold, verbose=False)
        simultaneous_model.fit(X_train_o, y_train_o, Aerfa, subtypes, p, M)

        for loc in range(len(dataset)):
            aerfa = Aerfa.iloc[:, loc]
            XX_test, yy_test = \
                X_test_o[list((X_test_o[:, 0] == dataset[loc])), :][:, 1:].astype(np.float64), \
                    y_test_o[list((X_test_o[:, 0] == dataset[loc]))]
            if len(XX_test) == 0:
                continue
            ####################################LWGAL####################################
            y_LWGAL = simultaneous_model.predict(add_intercept(XX_test), loc, p).flatten()
            C_index_LWGAL[eff, loc] = concordance_index(yy_test[:, 1], y_LWGAL, event_observed=yy_test[:, 0])

        ########################GPAL / no localized information borrowing#############################
        gwr_bw = bw[0]
        Aerfa = Kernel(distance_matrix, gwr_bw, dataset, 'bi-square')
        simultaneous_noib_model = LWGAL(lamd=lamda[best_noib_lamda_index], tol=0.01,
                                            max_iter=1000, threshold=threshold, verbose=False)
        simultaneous_noib_model.fit(X_train_o, y_train_o, Aerfa, subtypes, p, M)

        for loc in range(len(dataset)):
            aerfa = Aerfa.iloc[:, loc]
            XX_test, yy_test = \
                X_test_o[list((X_test_o[:, 0] == dataset[loc])), :][:, 1:].astype(np.float64), \
                    y_test_o[list((X_test_o[:, 0] == dataset[loc]))]
            if len(XX_test) == 0:
                continue
            ####################################GPAL####################################
            y_GPAL = simultaneous_noib_model.predict(add_intercept(XX_test), loc, p).flatten()
            C_index_GPAL[eff, loc] = concordance_index(yy_test[:, 1], y_GPAL,
                                                             event_observed=yy_test[:, 0])

        ########################MPC#############################
        coef_magnitude = magnitude_joint(X_train_o, y_train_o, threshold, best_magnitude_first, best_magnitude_second, 3)
        for loc in range(len(dataset)):
            XX_test, yy_test = \
                X_test_o[list((X_test_o[:, 0] == dataset[loc])), :][:, 1:].astype(np.float64), \
                    y_test_o[list((X_test_o[:, 0] == dataset[loc]))]
            if len(XX_test) == 0:
                continue
            y_magnitude = np.exp(add_intercept(XX_test) @ coef_magnitude[loc, :])
            C_index_magnitude[eff, loc] = concordance_index(yy_test[:, 1], y_magnitude, event_observed=yy_test[:, 0])

        ########################GWAL###############################
        gwr_bw = bw[best_gwal_index]
        Aerfa = Kernel(distance_matrix, gwr_bw, dataset, 'bi-square')
        for loc in range(len(dataset)):
            aerfa = Aerfa.iloc[:, loc]

            XX_train, yy_train = \
                X_train_o[list((X_train_o[:, 0] == dataset[loc])), :][:, 1:].astype(np.float64), \
                    y_train_o[list((X_train_o[:, 0] == dataset[loc]))]

            XX_test, yy_test = \
                X_test_o[list((X_test_o[:, 0] == dataset[loc])), :][:, 1:].astype(np.float64), \
                    y_test_o[list((X_test_o[:, 0] == dataset[loc]))]
            if len(XX_test) == 0:
                continue

            ####################################GWAL##############################
            coef, intercept = GWAL(X_train_o, y_train_o, aerfa, threshold)
            aft_weight_lasso_coef.append(coef)
            aft_weight_lasso_intercept.append(intercept)

            W = np.hstack((coef, intercept))
            y_GWAL = np.exp(add_intercept(XX_test) @ W)
            C_index_GWAL[eff, loc] = concordance_index(yy_test[:, 1], y_GWAL, event_observed=yy_test[:, 0])

            #################################AL################################
            coef, intercept = AL(XX_train, yy_train, threshold)
            aft_lasso_coef.append(coef)
            aft_lasso_intercept.append(intercept)

            W = np.hstack((coef, intercept))
            y_Lasso = np.exp(add_intercept(XX_test) @ W)
            C_index_Lasso[eff, loc] = concordance_index(yy_test[:, 1], y_Lasso, event_observed=yy_test[:, 0])

            #################################AR#################################
            coef, intercept = AR(XX_train, yy_train)
            aft_ridge_coef.append(coef)
            aft_ridge_intercept.append(intercept)

            W = np.hstack((coef, intercept))
            y_Ridge = np.exp(add_intercept(XX_test) @ W)
            C_index_Ridge[eff, loc] = concordance_index(yy_test[:, 1], y_Ridge, event_observed=yy_test[:, 0])


        print('Prediction results on the test sets')
        print('C_index_AR', np.average(C_index_Ridge[eff, :]))
        print('C_index_AL', np.average(C_index_Lasso[eff, :]))
        print('C_index_GPAL', np.average(C_index_GPAL[eff, :]))
        print('C_index_MPC', np.average(C_index_magnitude[eff, :]))
        print('C_index_GWAL', np.average(C_index_GWAL[eff, :]))
        print('C_index_Proposed', np.average(C_index_LWGAL[eff, :]))

        print('***********Coefficient estimation error***********')
        aft_ridge_coef_loss.append(Criteria().estimation_process(np.array(aft_ridge_coef), np.array(aft_ridge_intercept), beta))

        aft_lasso_coef_loss.append(Criteria().estimation_process(np.array(aft_lasso_coef), np.array(aft_lasso_intercept), beta))
        aft_lasso_select.append(Criteria().selection_process(np.array(aft_lasso_coef), beta))

        aft_weight_lasso_coef_loss.append(Criteria().estimation_process(np.array(aft_weight_lasso_coef), np.array(aft_weight_lasso_intercept), beta))
        aft_weight_lasso_select.append(Criteria().selection_process(np.array(aft_weight_lasso_coef), beta))

        magnitude_coef_loss.append(Criteria().estimation_process(coef_magnitude[:, :-1], coef_magnitude[:, -1], beta))
        magnitude_select.append(Criteria().selection_process(coef_magnitude[:, :-1], beta))

        sim_noib_coef_loss.append(Criteria().estimation_process(np.array(simultaneous_noib_model.coef_.reshape((M, p))), np.array(simultaneous_noib_model.intercept_), beta))
        sim_noib_select.append(Criteria().selection_process(np.array(simultaneous_noib_model.coef_.reshape((M, p))), beta))

        sim_coef_loss.append(Criteria().estimation_process(np.array(simultaneous_model.coef_.reshape((M, p))), np.array(simultaneous_model.intercept_), beta))
        sim_select.append(Criteria().selection_process(np.array(simultaneous_model.coef_.reshape((M, p))), beta))

        print("Simulation", eff + 1, "AR, AL, GPAL, MPC, GWAL, Proposed", end='')
        print(aft_ridge_coef_loss, aft_lasso_coef_loss, sim_noib_coef_loss,
              magnitude_coef_loss, aft_weight_lasso_coef_loss, sim_coef_loss)

        print("Selection", eff + 1, "AL, GPAL, MPC, GWAL, Proposed", end='')
        print(aft_lasso_select, sim_noib_select, magnitude_select, aft_weight_lasso_select, sim_select)

        coef_MAB_loss[0, eff] = aft_ridge_coef_loss[0][0]
        coef_MAB_loss[1, eff] = aft_lasso_coef_loss[0][0]
        coef_MAB_loss[2, eff] = sim_noib_coef_loss[0][0]
        coef_MAB_loss[3, eff] = magnitude_coef_loss[0][0]
        coef_MAB_loss[4, eff] = aft_weight_lasso_coef_loss[0][0]
        coef_MAB_loss[5, eff] = sim_coef_loss[0][0]

        coef_MSE_loss[0, eff] = aft_ridge_coef_loss[0][1]
        coef_MSE_loss[1, eff] = aft_lasso_coef_loss[0][1]
        coef_MSE_loss[2, eff] = sim_noib_coef_loss[0][1]
        coef_MSE_loss[3, eff] = magnitude_coef_loss[0][1]
        coef_MSE_loss[4, eff] = aft_weight_lasso_coef_loss[0][1]
        coef_MSE_loss[5, eff] = sim_coef_loss[0][1]

        TP[0, eff] = aft_lasso_select[0][0]
        TP[1, eff] = sim_noib_select[0][0]
        TP[2, eff] = magnitude_select[0][0]
        TP[3, eff] = aft_weight_lasso_select[0][0]
        TP[4, eff] = sim_select[0][0]

        Model_Size[0, eff] = aft_lasso_select[0][1]
        Model_Size[1, eff] = sim_noib_select[0][1]
        Model_Size[2, eff] = magnitude_select[0][1]
        Model_Size[3, eff] = aft_weight_lasso_select[0][1]
        Model_Size[4, eff] = sim_select[0][1]

        Cindex[0, eff] = np.average(C_index_Ridge[eff, :])
        Cindex[1, eff] = np.average(C_index_Lasso[eff, :])
        Cindex[2, eff] = np.average(C_index_GPAL[eff, :])
        Cindex[3, eff] = np.average(C_index_magnitude[eff, :])
        Cindex[4, eff] = np.average(C_index_GWAL[eff, :])
        Cindex[5, eff] = np.average(C_index_LWGAL[eff, :])

        print('Saving coefficient estimates...\n\n\n')
        aft_ridge_coef, aft_lasso_coef, aft_weight_lasso_coef = np.array(aft_ridge_coef), np.array(
            aft_lasso_coef), np.array(aft_weight_lasso_coef)
        aft_ridge_intercept, aft_lasso_intercept, aft_weight_lasso_intercept = np.array(aft_ridge_intercept), \
            np.array(aft_lasso_intercept), np.array(aft_weight_lasso_intercept)
        sim_noib_coef, sim_noib_intercept = np.array(simultaneous_noib_model.coef_.reshape((M, p))), np.array(
            simultaneous_noib_model.intercept_)
        sim_coef, sim_intercept = np.array(simultaneous_model.coef_.reshape((M, p))), np.array(
            simultaneous_model.intercept_)
        aft_ridge_fin = np.hstack((aft_ridge_coef, aft_ridge_intercept.reshape(-1, 1)))
        aft_lasso_fin = np.hstack((aft_lasso_coef, aft_lasso_intercept.reshape(-1, 1)))
        aft_weight_lasso_fin = np.hstack((aft_weight_lasso_coef, aft_weight_lasso_intercept.reshape(-1, 1)))
        sim_noib_fin = np.hstack((sim_noib_coef, sim_noib_intercept.reshape(-1, 1)))
        sim_fin = np.hstack((sim_coef, sim_intercept.reshape(-1, 1)))

        output_dir = 'estimated_coef/repeat_' + str(eff + 1) + '_random_' + str(random_state)
        if output_dir[-1] != "/":
            output_dir += "/"
        if not os.path.isdir(output_dir):
            print("Directory doesn't exist, creating it")
            os.makedirs(output_dir, exist_ok=True)
        pd.DataFrame(aft_ridge_fin).to_excel(output_dir + "Coef_AR.xlsx")
        pd.DataFrame(aft_lasso_fin).to_excel(output_dir + "Coef_AL.xlsx")
        pd.DataFrame(sim_noib_fin).to_excel(output_dir + "Coef_GPAL.xlsx")
        pd.DataFrame(coef_magnitude).to_excel(output_dir + "Coef_MPC.xlsx")
        pd.DataFrame(aft_weight_lasso_fin).to_excel(output_dir + "Coef_GWAL.xlsx")
        pd.DataFrame(sim_fin).to_excel(output_dir + "Coef_Proposed.xlsx")
        eff += 1
    except Exception as e:
        print(f"random_state={random_state} failed: {type(e).__name__}: {e}")
    continue
print('All simulation attempts finished')
print('Completed replicates:', eff, 'of', effective_repeat)
if eff < effective_repeat:
    warnings.warn(f'Only {eff} of {effective_repeat} requested replicates completed.')

if eff == 0:
    raise RuntimeError("No valid simulation repetition was completed; no summary can be computed.")

coef_MAB_valid = coef_MAB_loss[:, :eff]
coef_MSE_valid = coef_MSE_loss[:, :eff]
TP_valid = TP[:, :eff]
Model_Size_valid = Model_Size[:, :eff]
Cindex_valid = Cindex[:, :eff]

coef_MAB_average = coef_MAB_valid.mean(axis=1)
coef_MAB_std = coef_MAB_valid.std(axis=1)
coef_MSE_average = coef_MSE_valid.mean(axis=1)
coef_MSE_std = coef_MSE_valid.std(axis=1)
TP_average = TP_valid.mean(axis=1)
TP_std = TP_valid.std(axis=1)
Model_Size_average = Model_Size_valid.mean(axis=1)
Model_Size_std = Model_Size_valid.std(axis=1)
Cindex_average = Cindex_valid.mean(axis=1)
Cindex_std = Cindex_valid.std(axis=1)

output_dir = 'evaluation_result'
if output_dir[-1] != "/":
    output_dir += "/"
if not os.path.isdir(output_dir):
    print("Directory doesn't exist, creating it")
    os.makedirs(output_dir, exist_ok=True)

result = {}
result['AR_coef_average_MAB_loss(std)'] = [
    str(round(coef_MAB_average[0], 6)) + ' (' + str(round(coef_MAB_std[0], 6)) + ')']
result['AL_coef_average_MAB_loss(std)'] = [
    str(round(coef_MAB_average[1], 6)) + ' (' + str(round(coef_MAB_std[1], 6)) + ')']
result['GPAL_coef_average_MAB_loss(std)'] = [
    str(round(coef_MAB_average[2], 6)) + ' (' + str(round(coef_MAB_std[2], 6)) + ')']
result['MPC_coef_average_MAB_loss(std)'] = [
    str(round(coef_MAB_average[3], 6)) + ' (' + str(round(coef_MAB_std[3], 6)) + ')']
result['GWAL_coef_average_MAB_loss(std)'] = [
    str(round(coef_MAB_average[4], 6)) + ' (' + str(round(coef_MAB_std[4], 6)) + ')']
result['Proposed_coef_average_MAB_loss(std)'] = [
    str(round(coef_MAB_average[5], 6)) + ' (' + str(round(coef_MAB_std[5], 6)) + ')']

result['AR_coef_average_MSE_loss(std)'] = [
    str(round(coef_MSE_average[0], 7)) + ' (' + str(round(coef_MSE_std[0], 7)) + ')']
result['AL_coef_average_MSE_loss(std)'] = [
    str(round(coef_MSE_average[1], 7)) + ' (' + str(round(coef_MSE_std[1], 7)) + ')']
result['GPAL_coef_average_MSE_loss(std)'] = [
    str(round(coef_MSE_average[2], 7)) + ' (' + str(round(coef_MSE_std[2], 7)) + ')']
result['MPC_coef_average_MSE_loss(std)'] = [
    str(round(coef_MSE_average[3], 7)) + ' (' + str(round(coef_MSE_std[3], 7)) + ')']
result['GWAL_coef_average_MSE_loss(std)'] = [
    str(round(coef_MSE_average[4], 7)) + ' (' + str(round(coef_MSE_std[4], 7)) + ')']
result['Proposed_coef_average_MSE_loss(std)'] = [
    str(round(coef_MSE_average[5], 7)) + ' (' + str(round(coef_MSE_std[5], 7)) + ')']

result['AL_tp(std)'] = [
    str(round(TP_average[0], 3)) + ' (' + str(round(TP_std[0], 3)) + ')']
result['GPAL_tp(std)'] = [
    str(round(TP_average[1], 3)) + ' (' + str(round(TP_std[1], 3)) + ')']
result['MPC_tp(std)'] = [
    str(round(TP_average[2], 3)) + ' (' + str(round(TP_std[2], 3)) + ')']
result['GWAL_tp(std)'] = [
    str(round(TP_average[3], 3)) + ' (' + str(round(TP_std[3], 3)) + ')']
result['Proposed_tp(std)'] = [
    str(round(TP_average[4], 3)) + ' (' + str(round(TP_std[4], 3)) + ')']

result['AL_model_size(std)'] = [
    str(round(Model_Size_average[0], 3)) + ' (' + str(round(Model_Size_std[0], 3)) + ')']
result['GPAL_model_size(std)'] = [
    str(round(Model_Size_average[1], 3)) + ' (' + str(round(Model_Size_std[1], 3)) + ')']
result['MPC_model_size(std)'] = [
    str(round(Model_Size_average[2], 3)) + ' (' + str(round(Model_Size_std[2], 3)) + ')']
result['GWAL_model_size(std)'] = [
    str(round(Model_Size_average[3], 3)) + ' (' + str(round(Model_Size_std[3], 3)) + ')']
result['Proposed_model_size(std)'] = [
    str(round(Model_Size_average[4], 3)) + ' (' + str(round(Model_Size_std[4], 3)) + ')']

result['AR_average_Cindex(std)'] = [
    str(round(Cindex_average[0], 3)) + ' (' + str(round(Cindex_std[0], 3)) + ')']
result['AL_average_Cindex(std)'] = [
    str(round(Cindex_average[1], 3)) + ' (' + str(round(Cindex_std[1], 3)) + ')']
result['GPAL_average_Cindex(std)'] = [
    str(round(Cindex_average[2], 3)) + ' (' + str(round(Cindex_std[2], 3)) + ')']
result['MPC_average_Cindex(std)'] = [
    str(round(Cindex_average[3], 3)) + ' (' + str(round(Cindex_std[3], 3)) + ')']
result['GWAL_average_Cindex(std)'] = [
    str(round(Cindex_average[4], 3)) + ' (' + str(round(Cindex_std[4], 3)) + ')']
result['Proposed_average_Cindex(std)'] = [
    str(round(Cindex_average[5], 3)) + ' (' + str(round(Cindex_std[5], 3)) + ')']

result['Completed_repeats'] = [eff]
result['Target_repeats'] = [effective_repeat]
pd.DataFrame(result).to_excel(output_dir + "Result.xlsx")
