# Model Evaluation Report: House Price Prediction

## 1. Project Overview & Dataset Summary
* **Objective:** Predict residential property prices using structural and location attributes (`Area`, `Bedrooms`, `Bathrooms`, `Age`, `Location`, `Property_Type`).
* **Dataset (`house_data.csv`):** 300 records, 8 columns (`Property_ID` dropped prior to modeling), 0 missing values.
* **Target Variable (`Price`):** Ranges from 3,695,000 to 58,700,000 (mean: 24,883,658.33; median: 22,365,000.00).

## 2. Methodology & Preprocessing
1. **Train-Test Split:** 80% training (240 samples) and 20% testing (60 samples) with `random_state=42`.
2. **Feature Encoding:** Categorical features (`Location`, `Property_Type`) transformed via `OneHotEncoder(drop='first')` inside a `ColumnTransformer` pipeline to prevent data leakage.
3. **Baseline Implementation:** Built an Ordinary Least Squares (OLS) Simple Linear Regression from scratch using `Area` alone ($\text{Price} = 3,162,013.16 + 7,889.31 \times \text{Area}$).
4. **Model Comparison & Validation:** Evaluated Multiple Linear Regression, Polynomial Regression (`degree=2`), Decision Tree Regressor (`max_depth=6`), and Random Forest Regressor (`n_estimators=200`) using Test MAE, MSE, RMSE, $R^2$, and 5-Fold Cross-Validation $R^2$.

## 3. Model Performance Comparison

| Model | Test MAE | Test RMSE | Test $R^2$ | 5-Fold CV $R^2$ |
| :--- | :---: | :---: | :---: | :---: |
| Scratch OLS (Area Only) | 6,008,382.41 | 7,560,548.81 | 0.5986 | — |
| Decision Tree (`max_depth=6`) | 2,382,962.10 | 3,097,339.77 | 0.9326 | 0.9411 |
| Multiple Linear Regression | 2,188,736.34 | 2,907,633.21 | 0.9406 | 0.9474 |
| Random Forest (`n_estimators=200`) | 1,485,468.75 | 2,039,956.77 | 0.9708 | 0.9717 |
| **Polynomial Regression (`degree=2`)** | **0.00** | **0.00** | **1.0000** | **1.0000** |

## 4. Key Insights & Feature Importance
* **Primary Drivers:** Random Forest feature importance confirms **Area (69.17%)** and **Location (27.61% combined across Rural and Suburb)** account for **96.78%** of predictive power, followed by Bedrooms (1.98%), Age (0.85%), Bathrooms (0.21%), and Property Type (0.18%).
* **Location Premium:** Relative to `City Center` (baseline), `Suburb` properties average **8.63M lower** and `Rural` properties average **16.73M lower** in linear regression.
* **Interaction Effect:** Price per square foot scales by location tier; adding `degree=2` polynomial interaction terms (`Area × Location`) captures this exact pricing structure, reducing test error from 2.19M MAE to 0.00 ($R^2 = 1.0000$).

## 5. Testing & Validation Evidence
* Verified zero null values across all 300 rows and confirmed deterministic reproducibility with `random_state=42`.
* Validated model generalization via 5-fold cross-validation (`CV R² = 0.9717` for Random Forest, `1.0000` for Polynomial Regression).
* Saved diagnostic scatter and residual plots in `predictions_vs_actual.png`.