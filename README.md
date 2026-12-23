# LWGAL: Locally Weighted Group AFT-Lasso

This repository provides the Python implementation of the proposed locally weighted group AFT-Lasso (LWGAL) method for integrative survival analysis across multiple cancer datasets. LWGAL incorporates a data-driven weighting mechanism for adaptive information borrowing and group penalization for shared prognostic gene identification.

## 1. Code Description

The main Python scripts and their corresponding functionalities are described below:

- `criteria.py`: Implements the evaluation criteria for coefficient estimation (MAE and MSE) and variable selection (TP and MS).
- `generated_data.py`: Generates simulated survival datasets under different inter-dataset relationship and covariate correlation structures.
- `LWGAL.py`: Implements the proposed method, including product-weighted data transformation, group identification, block coordinate descent, and prediction.
- `IntePanCancer.py`: Implements the magnitude-based penalized comparator (MPC; Wang, Wu and Ma, 2019, *Genes*, 10(8), 604).
- `relation.py`: Constructs the inter-dataset relationship matrix based on cross-dataset prediction losses.
- `sim.py`: Conducts simulation studies, including hyperparameter selection, model fitting, performance evaluation, and result saving.
- `util.py`: Provides auxiliary functions for Kaplan–Meier weighting, kernel weighting, data preprocessing, and alternative AFT methods.

The simulation driver includes AFT-Ridge (AR), AFT-Lasso (AL), group-penalized AFT-Lasso (GPAL), the magnitude-based penalized comparator (MPC), locally weighted AFT-Lasso (GWAL), and the proposed LWGAL method (Proposed). The candidate values of the hyperparameters for each method are provided in Table S1 of the Supporting Material.

## 2. Software Requirements

The simulation studies were implemented in Python 3.10.10 on a Linux
server equipped with Intel Xeon E5-2660 v3 processors and 128 GB RAM.
Python 3.10 is recommended for running the provided code.
The main Python dependencies, recommended version requirements,
and their corresponding functionalities are listed below:

| Package      | Version requirement | Functionality |
|--------------|--------------------| --- |
| numPy        | >= 1.23.5          | Numerical computations, matrix operations, and random data generation |
| pandas       | >= 2.1.0           | Data manipulation and result organization |
| sciPy        | >= 1.11.0          | Scientific computing and block-diagonal matrix construction |
| scikit-learn | >= 1.3.0           | Data preprocessing, penalized regression, and cross-validation |
| joblib       | >= 1.3.0           | Parallel computing for hyperparameter selection |
| lifelines    | >= 0.30.0          | Concordance index calculation for survival prediction evaluation |
| openpyxl     | >= 3.1.0           | Exporting simulation data and results to Excel files |

All required packages can be installed in a Python 3.10 environment
using the following command:

```bash
python -m pip install "numpy>=1.23.5,<2.0" "pandas>=2.1.0,<3.0" "scipy>=1.11.0" "scikit-learn>=1.3.0" "joblib>=1.3.0" "lifelines>=0.30.0,<0.31" "openpyxl>=3.1.0"
```

## 3. Running the Simulation

From the repository directory, run the following command. The three output directories are created automatically:

```bash
python sim.py
```

The default setting uses ten datasets, 500 covariates (5 clinical and 495 gene covariates, including 20 active genes), R1, auto-regressive covariance, and Gaussian noise with standard deviation 0.1. Dataset sizes are initially drawn with mean 300 and standard deviation 60. Other settings can be specified by modifying the corresponding parameters in `sim.py`:

| Parameter | Description |
| --- | --- |
| `pc`, `pg`, `indp` | Numbers of clinical covariates, gene covariates, and active genes |
| `n`, `ns` | Mean and standard deviation of the initially sampled dataset sizes |
| `wm`, `sm` | Numbers of datasets in the two signal groups |
| `relationship_structure` | Inter-dataset relationship structure (`R1` or `R2`) |
| `correlation_structure` | Covariate correlation structure (`AR` or `Band`) |
| `sigma` | Standard deviation of Gaussian log-time errors (e.g., 0.1, 0.2, or 0.3) |
| `alpha`, `theta` | Candidate relationship scaling parameters |
| `lamda`, `bw`, `n_fold` | Penalty and bandwidth grids, and number of cross-validation folds |
| `magnitude_first_params`, `magnitude_second_params`| Candidate tuning parameter values for MPC|
| `n_jobs` | Number of parallel workers for LWGAL cross-validation |
| `repeat_number`, `effective_repeat` | Maximum attempted replicates and target number of successful replicates |

For each replicate, 75% of the observations in each dataset are used for training and 25% for testing. LWGAL jointly selects `lamda`, `bw`, `alpha`, and `theta` using five-fold cross-validation. For users applying LWGAL to their own datasets, the input data should contain a dataset identifier in the first column, followed by a common set of covariates, an event indicator (1 for an observed event and 0 for censoring), and a positive observed survival time in the last column. Observations should be sorted by increasing observed survival time within each dataset before Kaplan–Meier weights are calculated.

## 4. Output Directories

The simulated data and results are stored in the following directories:

- `simulation_data`: Stores the simulated datasets, true coefficients, and relationship matrices for individual replicates.
- `estimated_coef`: Stores six coefficient files (`Coef_AR.xlsx`, `Coef_AL.xlsx`, `Coef_GPAL.xlsx`, `Coef_MPC.xlsx`, `Coef_GWAL.xlsx`, `Coef_Proposed.xlsx`) for each successful replicate. Rows follow dataset order; the final column is the intercept.
- `evaluation_result`: Stores `Result.xlsx` with summary statistics for coefficient estimation, variable selection (excluding AR), and predictive performance, together with completed and target replicate counts.

## 5. Computational Efficiency

The implementation precomputes projection matrices for reuse in block coordinate descent and removes observations with zero product weights from each weighted design block. Candidate hyperparameter combinations are evaluated in parallel using joblib. Users can adjust `n_jobs` in `sim.py` to match available CPU resources and memory.

The dense block-diagonal design and cached projection matrices can require substantial memory as the sample size, number of covariates, or number of datasets increases. For substantially larger datasets, a smaller worker count, a manageable hyperparameter grid, or scientifically justified feature screening may be useful.

A detailed analysis of the computational complexity, together with numerical results on computational efficiency and scalability under various simulation settings, is provided in the Supporting Material S1.3 of the manuscript.
