# Module 2 - Analytics Pipeline

## Overview

This module performs a complete analytics and machine-learning workflow using the Titanic dataset.

The dataset is loaded exactly once using Seaborn in `01_eda.py` and immediately saved as `titanic.csv`. The modeling stage in `02_modeling.py` reads this committed CSV instead of calling `sns.load_dataset()` again.

---

## Dataset Profile

Dataset shape:

- Rows: 891
- Columns: 15

Class balance:

- Not survived: 61.62%
- Survived: 38.38%

A stratified train/test split was therefore used so that both sets preserve approximately the same class distribution.

---

## Missing Value Handling

Measured missing percentages:

- `deck`: 77.217%
- `age`: 19.865%
- `embarked`: 0.224%
- `embark_town`: 0.224%

Cleaning decisions:

- `embarked`: under 5% missing, so affected rows were dropped.
- `embark_town`: under 5% missing, so affected rows were dropped.
- `age`: between 5% and 30% missing, so median imputation was used.
- `deck`: 77.217% missing, so the column was dropped because imputation would be unreliable.

---

## Univariate Analysis

### Age

IQR-based outlier count:

- 65 outliers

### Fare

IQR-based outlier count:

- 114 outliers

Fare central tendency:

- Mean: 32.10
- Median: 14.45
- Mode: 8.05

Because:

`mean > median > mode`

the fare distribution is strongly right-skewed.

---

## Survival Analysis

### By Sex

- Female survival rate: 74.04%
- Male survival rate: 18.89%

### By Passenger Class

- Class 1: 62.62%
- Class 2: 47.28%
- Class 3: 24.24%

### By Sex and Passenger Class

- Female, Class 1: 96.74%
- Female, Class 2: 92.11%
- Female, Class 3: 50.00%
- Male, Class 1: 36.89%
- Male, Class 2: 15.74%
- Male, Class 3: 13.54%

Sex and passenger class both show strong relationships with survival. First-class female passengers had the highest survival rate, while third-class male passengers had the lowest.

---

## Correlation Analysis

The correlation matrix uses exactly:

- survived
- pclass
- age
- sibsp
- parch
- fare

The two strongest absolute off-diagonal correlations were:

1. `pclass` vs `fare`: -0.548
2. `sibsp` vs `parch`: 0.415

The negative relationship between passenger class and fare reflects that lower numerical class values represent higher travel classes, which generally paid higher fares.

The positive relationship between `sibsp` and `parch` indicates that passengers travelling with spouses or siblings were also more likely to be travelling with parents or children.

---

## Multivariate Data Story

### Chart 1 - Survival by Sex and Passenger Class

Female passengers had substantially higher survival rates than male passengers across all passenger classes. First-class females had the strongest survival outcome, while third-class males had the weakest.

### Chart 2 - Age, Survival and Sex

Age alone does not separate survivors and non-survivors as clearly as sex. The chart shows that sex was a stronger factor associated with survival than age by itself.

### Chart 3 - Age, Fare, Survival and Passenger Class

Higher fares are associated with higher passenger classes, which also show stronger survival rates. Fare and class therefore appear to provide more useful survival information than age alone.

### Chart 4 - Family Size, Survival and Sex

Most passengers travelled in relatively small family groups. Very large family groups were less common among survivors, suggesting that travelling-group structure may also have influenced survival outcomes.

---

## EDA Standardization Check

Before standardization:

- Age mean: 29.3152
- Age standard deviation: 12.9776
- Fare mean: 32.0967
- Fare standard deviation: 49.6695

After z-score standardization:

- `age_z`: mean ≈ 0, standard deviation ≈ 1
- `fare_z`: mean ≈ 0, standard deviation ≈ 1

This standardization is only an EDA sanity check. The predictive models use their own train-only preprocessing pipeline.

---

## Modeling Preprocessing

Features used:

Numeric:
- pclass
- age
- sibsp
- parch
- fare

Categorical:
- sex
- embarked

Numeric preprocessing:

- Median imputation
- StandardScaler

Categorical preprocessing:

- Most-frequent imputation
- OneHotEncoder

All preprocessing is placed inside a scikit-learn Pipeline and is fitted using training data only.

---

## Classification Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8045 | 0.7931 | 0.6667 | 0.7244 | 0.8437 |
| Decision Tree | 0.7933 | 0.8636 | 0.5507 | 0.6726 | 0.8292 |
| Random Forest | 0.8156 | 0.8000 | 0.6957 | 0.7442 | 0.8287 |

---

## Imbalance Handling

| Strategy | Precision | Recall | F1 |
|---|---:|---:|---:|
| Baseline | 0.8000 | 0.6957 | 0.7442 |
| Class Weight Balanced | 0.7463 | 0.7246 | 0.7353 |
| SMOTE | 0.7463 | 0.7246 | 0.7353 |

The baseline Random Forest produced the highest F1 score of 0.7442.

SMOTE was applied only to the training data inside an imbalanced-learn pipeline. The test set was never oversampled.

---

## Random Forest Hyperparameter Tuning

GridSearchCV tuned:

- n_estimators
- max_depth
- max_features

Best parameters:

- `max_depth = 5`
- `max_features = sqrt`
- `n_estimators = 100`

Results:

- Best cross-validation F1: 0.7459
- OOB score: 0.8272
- Test Accuracy: 0.8156
- Test Precision: 0.8750
- Test Recall: 0.6087
- Test F1: 0.7179
- Test ROC-AUC: 0.8431

---

## Regression Side Task

A multivariate Linear Regression model was used to predict `fare`.

Metrics:

- MAE: 20.8094
- RMSE: 30.4731
- R²: 0.3999
- Adjusted R²: 0.3679

The residual analysis shows evidence of heteroscedasticity because the residual spread changes as predicted fare changes.

---

## Final Recommendation

I would deploy the baseline Random Forest classifier.

It achieved the highest accuracy of 0.8156, highest recall of 0.6957, and highest F1 score of 0.7442 among the three baseline classifiers. Logistic Regression produced the highest ROC-AUC of 0.8437, but its F1 score was lower at 0.7244. The Decision Tree had the highest precision but substantially lower recall.

Random Forest therefore provides the strongest overall balance for this survival-classification task.

---

## Saved Model

The complete fitted preprocessing and Random Forest classifier pipeline is saved as:

`best_titanic_pipeline.joblib`

The saved pipeline was reloaded using `joblib.load()` and tested on raw, unprocessed rows.

The predictions from the original and reloaded pipelines matched exactly.

---

## Run Instructions

Install dependencies from the project root:

```bash
python -m pip install -r requirements.txt