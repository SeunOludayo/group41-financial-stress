# Mobile Money Liquidity Stress Prediction

Predicting 30-day client liquidity stress using mobile money behavioral data. Features high-impact rolling aggregations (slopes, cv, ratios), automated hyperparameter tuning (Optuna), robust out-of-fold multi-model ensembling (LightGBM, XGBoost, CatBoost), Platt calibration scaling, and SHAP model explainability.

# Repository Structure

Liquidity-Stress-Prediction/
│
├── README.md
├── Updated_liquidity_prediction_group41.ipynb
├── requirements.txt
├── .gitignore
│
└── data/
    └── (datasets excluded from public GitHub)

The notebook currently reads Train_finance.csv and Test_finance.csv from the directory specified by DATA_DIR. The data/ folder above is a suggested organisation; update DATA_DIR if you adopt it.

# How to Run
Option 1: Google Colab
1. Upload the notebook to Google Colab.
2. Upload Train_finance.csv and Test_finance.csv to the Colab /content directory.
3. Set the notebook configuration to:
   DATA_DIR = '/content'
4. Run the notebook cells in order, from dependency installation through submission generation.
5. Allow time for Optuna tuning and cross-validation model training.
6. Retrieve submission.csv from the Colab session. The final download cell is designed for Google Colab.
Option 2: Local Jupyter environment
1. Clone or download the repository.
2. Install the dependencies listed above.
3. Place the two CSV files in the project directory, or update DATA_DIR to their location.
4. Set:
   DATA_DIR = '.'
5. Open the notebook in Jupyter Notebook or JupyterLab and run the cells in order.
Quick test mode
The notebook includes a QUICK setting:
QUICK = True
This reduces the training sample, tuning time, number of random seeds, and number of folds to support a quicker smoke test. Set QUICK = False for the full workflow.

# Liquidity Stress Prediction Using Mobile Money Behaviour
Project Overview
This project develops machine-learning models to predict whether a customer will experience liquidity stress within the next 30 days, using historical mobile-money behaviour and related customer information.

The target variable is liquidity_stress_next_30d. The notebook builds behavioural and cash-flow features from six months of transaction history, trains multiple gradient-boosting models, combines their predictions, evaluates the results, and generates a submission file.
Note: This README describes the workflow implemented in the accompanying notebook. Add the dataset provider, project/team details, and any competition or research context where appropriate; those details are not specified in the notebook.

Objectives
- Explore the relationship between customer characteristics and the liquidity-stress target.
- Engineer features that summarise transaction behaviour, activity patterns, inflows, outflows, and balances.
- Compare raw input features with engineered features.
- Tune a LightGBM model using Optuna.
- Train and compare LightGBM, CatBoost, and XGBoost classifiers.
- Blend model predictions and assess whether Platt scaling improves calibration.
- Generate performance plots and use SHAP to interpret feature importance.
- Produce a CSV file containing predicted liquidity-stress probabilities for the test dataset.

The notebook currently reads Train_finance.csv and Test_finance.csv from the directory specified by DATA_DIR. The data/ folder above is a suggested organisation; update DATA_DIR if you adopt it.
Dataset
| File | Purpose |
|---|---|
| `Train_finance.csv` | Training observations, including the target variable |
| `Test_finance.csv` | Test observations for which predictions are generated |

The code expects the following identifier and target columns:
- Identifier: ID
- Target: liquidity_stress_next_30d
The categorical columns explicitly handled by the notebook are:
- gender
- region
- smartphone
- segment
- earning_pattern
The feature-engineering code also expects six monthly observations (M1–M6) for the transaction and balance fields it uses. M1 is treated as the most recent month.

Data access: The original CSV datasets are not included in this repository. Place the authorised data files in the expected location before running the notebook. Do not publish confidential, personal, or identifiable financial information.
Methodology
1. Data loading and exploratory analysis
The notebook loads the training and test datasets, checks their dimensions and missing-value counts, calculates the target prevalence, and examines liquidity-stress rates across customer segments and selected categorical variables.
2. Feature engineering
The build() function creates additional features from the six-month behavioural history.

Feature groups include:
- Transaction value: sums, means, standard deviations, coefficients of variation, maxima, and trends.
- Transaction volume: total volume, activity months, and recent-versus-older activity.
- Transaction counterparties: averages and trends in the number of companies, merchants, banks, recipients, senders, and agents.
- Customer cash flows: inflows, outflows, spending, and net cash flow.
- Balance behaviour: average and minimum balances, trends, drawdown, and balance-to-flow ratios.
- Behavioural ratios: withdrawal-to-deposit, send-to-receive, cash-in/cash-out shares, and other transaction relationships.
- Customer activity and affordability proxies: ARPU-related ratios and an activity–inflow interaction.
The categorical variables are retained as categorical features for LightGBM and CatBoost. Integer-coded versions are created for XGBoost.
3. Baseline comparison
A LightGBM cross-validation experiment compares raw columns with the combined raw and engineered feature set.
4. Hyperparameter optimisation
Optuna searches for LightGBM hyperparameters. The objective is a composite metric:

Composite score = 0.6 × Log Loss + 0.4 × (1 − ROC AUC)

Lower values indicate better performance under this chosen metric.
5. Model training
The notebook trains three classifiers:
- LightGBM
- CatBoost
- XGBoost
Stratified K-fold cross-validation and multiple random seeds are used to produce out-of-fold predictions for the training data and averaged predictions for the test data.
6. Prediction blending and calibration
The three model predictions are combined in logit space. The notebook optimises blending weights and evaluates Platt scaling using logistic regression. It selects the calibrated or uncalibrated blend according to the composite score calculated in the notebook.

For a rigorous, unbiased final performance estimate, blending-weight optimisation and calibration should be assessed using a separate validation procedure or nested cross-validation. The current workflow uses the full set of OOF predictions to optimise blending weights, so its reported blend evaluation may be optimistic.
7. Evaluation and interpretation
The notebook produces:
- ROC curve and ROC AUC
- Calibration curve
- Predicted-score distributions for the two target classes
- SHAP-based feature importance and a SHAP summary plot
8. Submission generation
The final test probabilities are clipped to avoid exact zero or one values and saved as:

submission.csv

The output contains the ID and liquidity_stress_next_30d columns.
Tools and Libraries
The notebook uses Python and the following main libraries:
- NumPy and pandas — data manipulation
- Matplotlib — visualisation
- scikit-learn — cross-validation, metrics, and logistic-regression calibration
- LightGBM, CatBoost, and XGBoost — gradient-boosting models
- Optuna — hyperparameter optimisation
- SHAP — model interpretation
- SciPy — prediction blending optimisation

Install the dependencies with:
pip install numpy pandas matplotlib scikit-learn scipy optuna shap catboost lightgbm xgboost jupyter

# Configuration
The main settings are defined in the notebook:
| Setting | Purpose |
|---|---|
| `DATA_DIR` | Directory containing the CSV files |
| `TRAIN_FILE`, `TEST_FILE` | Input filenames |
| `TARGET`, `ID` | Target and identifier columns |
| `QUICK` | Enables reduced-data testing |
| `TUNE_SECONDS` | Optuna optimisation time budget |
| `SEEDS` | Random seeds used for final model training |
| `N_FOLDS` | Number of folds used for final model training |
| `N_JOBS` | Number of CPU workers used where supported |

# Outputs
The notebook creates or displays:
- Engineered training and test feature matrices during execution
- Out-of-fold and test predictions for each model
- Blending weights and evaluation metrics
- ROC, calibration, and score-distribution plots
- SHAP feature-importance results
- submission.csv
# Reproducibility and Limitations
- Run the notebook cells in order because later sections depend on variables and functions defined earlier.
- The full workflow can be computationally intensive, particularly Optuna tuning and repeated cross-validation.
- The notebook expects the input data to contain the columns used by the feature-engineering function.
- The current blend optimisation and evaluation procedure can produce optimistic performance estimates. Use nested cross-validation or a separate validation set for a more reliable final assessment.
- The SHAP analysis refits LightGBM on the full training data for interpretation; it is not an independent evaluation of generalisation performance.
- Results depend on the input data, library versions, and execution environment.

# Responsible Data Use
Financial and mobile-money behaviour can be sensitive. Use the dataset only with appropriate authorisation, protect customer confidentiality, and avoid committing private datasets, credentials, or personally identifiable information to a public repository.
# Project Status
The notebook contains an end-to-end modelling workflow, from data preparation and feature engineering to model evaluation, interpretation, and submission generation. Further validation and reproducibility checks are recommended before treating the reported blended performance as a final independent estimate.
