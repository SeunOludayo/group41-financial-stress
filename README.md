# Mobile Money Liquidity Stress Prediction

Predicting 30-day client liquidity stress using mobile money behavioral data. Features high-impact rolling aggregations (slopes, cv, ratios), automated hyperparameter tuning (Optuna), robust out-of-fold multi-model ensembling (LightGBM, XGBoost, CatBoost), Platt calibration scaling, and SHAP model explainability.

## Project Structure
- `liquidity_prediction.ipynb` : The main Jupyter/Colab notebook containing the complete pipeline.
- `README.md` : This overview.
- `.gitignore` : Tells GitHub to ignore temporary files (like dataset CSVs or submission files).

## How to Run
1. Open `liquidity_prediction.ipynb` in Google Colab.
2. Upload your `Train_finance.csv` and `Test_finance.csv` datasets to the `/content` folder.
3. Run all cells to train the models, calibrate predictions, and generate `submission.csv`.
