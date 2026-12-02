# Home Credit Default Risk Prediction

An end-to-end machine learning project exploring how applicant financial, demographic, and credit-related information can be used to predict payment difficulties.

## Project Overview

The project is based on the [Home Credit Default Risk Kaggle competition](https://www.kaggle.com/competitions/home-credit-default-risk), a real-world credit risk prediction challenge organized by Home Credit. This version of the project was developed as part of a university class assignment using a prepared version of the competition dataset.

The objective is to develop machine learning models that can identify applicants who may experience payment difficulties based on their financial, demographic, employment, and credit-related information.



## Objective

Develop machine learning models that can distinguish between applicants who experience payment difficulties and those who do not.

The target variable is `TARGET`:

- `1`: Applicant experiences payment difficulties.
- `0`: Applicant does not experience payment difficulties.

## Dataset

The dataset was provided as part of a university class assignment based on the Home Credit Default Risk competition.

It contains applicant information, including:

- Demographic characteristics
- Financial information
- Employment and income details
- External credit-related scores
- Credit bureau information

The prepared dataset consists of:
- 171,202 labelled training observations.
- 61,500 test observations.
- 32 original predictor features, excluding the applicant ID and target variable.

**Note:** The prepared class-assignment dataset is not the complete original Kaggle competition dataset. The dataset files are not included in this repository.

### Required files

Place the following CSV files inside an `input/` directory:

```text
input/
├── train.csv
└── test.csv
```

## Project Workflow

### 1. Exploratory Data Analysis

Investigated the dataset to understand its structure, distributions, missing values, and relationships with the target variable.

Key areas explored:
- Target class imbalance.
- Missing-value patterns.
- Relationship between missingness and default rates.
- Unusual values in `DAYS_EMPLOYED`.
- Skewness and distributions of numerical features.
- Categorical feature distributions.

### 2. Data Preprocessing and Feature Engineering

Developed additional features to capture relationships that may be useful for predicting payment difficulties.

Key transformations include:
- Handling the special value in `DAYS_EMPLOYED`.
- Creating missing-value indicators.
- Generating external credit-score combinations and interactions.
- Creating financial ratios.
- Engineering age and employment-related features.
- Calculating group statistics within cross-validation folds.

The final modelling pipeline expands the original predictors into a 56-feature matrix.

### 3. Model Development

Started with baseline experiments using:
- Logistic Regression
- Random Forest

Further experiments explored:
- LightGBM
- XGBoost
- CatBoost

### 4. Cross-Validation and Ensemble Learning

The final modelling pipeline uses five-fold stratified cross-validation.

Key implementation details:
- Fold-specific preprocessing and categorical encoding.
- Group statistics calculated using training-fold data only.
- Out-of-fold (OOF) predictions for model evaluation.
- Test predictions averaged across the five folds.
- Equal-weight rank-based blending of LightGBM, XGBoost, and CatBoost.

## Model Performance

The final models were evaluated using out-of-fold ROC-AUC.

| Model | OOF ROC-AUC |
|---|---:|
| LightGBM | 0.75984 |
| XGBoost | 0.76107 |
| CatBoost | 0.76024 |
| **Equal-weight rank-based ensemble** | **0.762258** |

The ensemble achieved the highest OOF ROC-AUC among the evaluated configurations.

**Evaluation metric:** ROC-AUC (Area Under the Receiver Operating Characteristic Curve).

These results are cross-validation estimates from the prepared class-assignment dataset, not official Kaggle leaderboard scores.

## Technologies and Libraries

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- LightGBM
- XGBoost
- CatBoost
- SciPy
- Google Colab / Jupyter Notebook

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/EaintMM/home-credit-default-risk-prediction.git
cd home-credit-default-risk-prediction
```

### 2. Prepare the dataset

Create an `input/` directory and place the three required CSV files inside it.

The dataset is not distributed with this repository. Use the files provided with the original class assignment.

### 3. Install dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy lightgbm xgboost catboost
```

### 4. Run the notebook

Open `CreditDefaultPredictionNotebook.ipynb` in Google Colab or Jupyter Notebook.

For Google Colab users, mount Google Drive and update the project directory path in the notebook to match your own location.

Run the notebook sequentially, starting from the first section.

**Note:** The final modelling pipeline uses five-fold cross-validation with LightGBM, XGBoost, and CatBoost. Training can take some time depending on the available hardware.

## Repository Structure

```text
home-credit-default-risk-prediction/
│
├── input/
│   └── train.csv
│   └── test.csv
│
├── CreditDefaultPredictionNotebook.ipynb
├── README.md
└── .gitignore
```

## Key Learning Outcomes

Through this project, I explored and practiced:

- Exploratory data analysis for imbalanced classification.
- Identifying predictive information in missing-value patterns.
- Feature engineering using financial and applicant-related variables.
- Preventing data leakage during cross-validation.
- Training and evaluating gradient-boosting models.
- Generating out-of-fold predictions.
- Combining multiple models through rank-based ensemble learning.

## Future Improvements

Potential directions for further exploration include:
- Additional feature engineering using related credit-history data.
- Systematic hyperparameter optimization.
- Multi-seed cross-validation.
- Further investigation of ensemble strategies.

---

**Project Type:** Machine Learning / Binary Classification  
**Domain:** Credit Risk Prediction  
**Evaluation Metric:** ROC-AUC  
**Competition Reference:** [Home Credit Default Risk – Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk)
