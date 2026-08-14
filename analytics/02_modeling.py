import joblib
from sklearn.linear_model import LinearRegression

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from sklearn.model_selection import GridSearchCV
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
)


ANALYTICS_DIR = Path(__file__).resolve().parent
CSV_PATH = ANALYTICS_DIR / "titanic.csv"

CHARTS_DIR = ANALYTICS_DIR / "charts"
CHARTS_DIR.mkdir(exist_ok=True)


df = pd.read_csv(CSV_PATH)

print("Modeling dataset loaded from:")
print(CSV_PATH)

print("\nShape:")
print(df.shape)

print("\nClass balance:")
print(df["survived"].value_counts())

print("\nClass balance percentage:")
print(
    df["survived"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)
# ==========================================================
# TASK 7 - STRATIFIED TRAIN/TEST SPLIT
# ==========================================================

FEATURES = [
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked",
]

TARGET = "survived"

X = df[FEATURES].copy()
y = df[TARGET].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n" + "=" * 60)
print("STRATIFIED TRAIN/TEST SPLIT")
print("=" * 60)

print(f"\nTraining rows: {len(X_train)}")
print(f"Test rows: {len(X_test)}")

print("\nTraining class balance (%):")
print(
    y_train
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nTest class balance (%):")
print(
    y_test
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print(
    "\nStratification justification: "
    "The full dataset contains approximately "
    "61.62% non-survivors and 38.38% survivors. "
    "Using stratify=y preserves approximately the "
    "same class proportions in both training and "
    "test sets, making model evaluation more reliable."
)
# ==========================================================
# TASK 8 - TRAIN-ONLY PREPROCESSING
# ==========================================================

numeric_features = [
    "pclass",
    "age",
    "sibsp",
    "parch",
    "fare",
]

categorical_features = [
    "sex",
    "embarked",
]

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        ),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        ),
    ]
)

print("\n" + "=" * 60)
print("PREPROCESSING DESIGN")
print("=" * 60)

print(
    "\nNumeric features:",
    numeric_features
)

print(
    "Categorical features:",
    categorical_features
)

print(
    "\nNumeric preprocessing: "
    "median imputation followed by StandardScaler."
)

print(
    "Categorical preprocessing: "
    "most-frequent imputation followed by OneHotEncoder."
)

print(
    "\nImportant: the preprocessor is NOT fitted on the "
    "full dataset. It will be placed inside each model "
    "Pipeline and fitted using X_train only. The same "
    "fitted preprocessing steps will then transform "
    "X_test without refitting, preventing data leakage."
)
# ==========================================================
# TASK 9 - TRAIN THREE CLASSIFICATION MODELS
# ==========================================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=4,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),
}


trained_models = {}
results = []

print("\n" + "=" * 60)
print("MODEL TRAINING AND EVALUATION")
print("=" * 60)


for model_name, classifier in models.items():

    # Each model gets its own pipeline.
    # Preprocessing is therefore fitted on X_train only.
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    model_pipeline.fit(
        X_train,
        y_train
    )

    trained_models[model_name] = model_pipeline

    y_pred = model_pipeline.predict(
        X_test
    )

    y_probability = model_pipeline.predict_proba(
        X_test
    )[:, 1]

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred
    )

    recall = recall_score(
        y_test,
        y_pred
    )

    f1 = f1_score(
        y_test,
        y_pred
    )

    auc = roc_auc_score(
        y_test,
        y_probability
    )

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC_AUC": auc,
    })

    print(f"\n{model_name.upper()}")

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1 Score : {f1:.4f}"
    )

    print(
        f"ROC-AUC  : {auc:.4f}"
    )

    print("\nConfusion Matrix:")

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    print(cm)

    # Confusion matrix chart
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm
    )

    disp.plot()

    plt.title(
        f"{model_name} - Confusion Matrix"
    )

    plt.tight_layout()

    plt.savefig(
        ANALYTICS_DIR
        / "charts"
        / (
            model_name
            .lower()
            .replace(" ", "_")
            + "_confusion_matrix.png"
        )
    )

    plt.show()


# ==========================================================
# MODEL COMPARISON TABLE
# ==========================================================

results_df = pd.DataFrame(
    results
)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    results_df.round(4).to_string(
        index=False
    )
)
# ==========================================================
# TASK 10 - ROC CURVES
# ==========================================================

plt.figure(figsize=(8, 6))

for model_name, model_pipeline in trained_models.items():

    y_probability = model_pipeline.predict_proba(
        X_test
    )[:, 1]

    fpr, tpr, _ = roc_curve(
        y_test,
        y_probability
    )

    auc = roc_auc_score(
        y_test,
        y_probability
    )

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC={auc:.3f})"
    )


plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "ROC Curve Comparison"
)

plt.legend()

plt.tight_layout()

plt.savefig(
    ANALYTICS_DIR
    / "charts"
    / "roc_curve_comparison.png"
)

plt.show()
# ==========================================================
# DECISION TREE VISUALIZATION
# ==========================================================

decision_tree_pipeline = trained_models[
    "Decision Tree"
]

fitted_preprocessor = decision_tree_pipeline.named_steps[
    "preprocessor"
]

decision_tree_model = decision_tree_pipeline.named_steps[
    "classifier"
]

feature_names = (
    fitted_preprocessor
    .get_feature_names_out()
)

plt.figure(
    figsize=(22, 10)
)

plot_tree(
    decision_tree_model,
    feature_names=feature_names,
    class_names=[
        "Not Survived",
        "Survived"
    ],
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title(
    "Decision Tree - Titanic Survival"
)

plt.tight_layout()

plt.savefig(
    ANALYTICS_DIR
    / "charts"
    / "decision_tree.png"
)

plt.show()

# ============================================================
# TASK 11 - IMBALANCE HANDLING COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("IMBALANCE HANDLING COMPARISON")
print("=" * 60)

print("\nTraining class balance:")
print(y_train.value_counts())

print("\nTraining class balance (%):")
print(
    y_train.value_counts(normalize=True)
    .mul(100)
    .round(2)
)


# ------------------------------------------------------------
# 1. BASELINE RANDOM FOREST
# ------------------------------------------------------------

baseline_imbalance_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                random_state=42
            ),
        ),
    ]
)

baseline_imbalance_pipeline.fit(
    X_train,
    y_train
)

baseline_predictions = (
    baseline_imbalance_pipeline.predict(X_test)
)

baseline_precision = precision_score(
    y_test,
    baseline_predictions
)

baseline_recall = recall_score(
    y_test,
    baseline_predictions
)

baseline_f1 = f1_score(
    y_test,
    baseline_predictions
)


# ------------------------------------------------------------
# 2. CLASS WEIGHT = BALANCED
# ------------------------------------------------------------

balanced_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                class_weight="balanced",
                random_state=42
            ),
        ),
    ]
)

balanced_pipeline.fit(
    X_train,
    y_train
)

balanced_predictions = balanced_pipeline.predict(
    X_test
)

balanced_precision = precision_score(
    y_test,
    balanced_predictions
)

balanced_recall = recall_score(
    y_test,
    balanced_predictions
)

balanced_f1 = f1_score(
    y_test,
    balanced_predictions
)


# ------------------------------------------------------------
# 3. SMOTE
# ------------------------------------------------------------
# ImbPipeline ensures that preprocessing and SMOTE are fitted
# only during training. The test data is never oversampled.

smote_pipeline = ImbPipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "smote",
            SMOTE(
                random_state=42
            ),
        ),
        (
            "classifier",
            RandomForestClassifier(
                random_state=42
            ),
        ),
    ]
)

smote_pipeline.fit(
    X_train,
    y_train
)

smote_predictions = smote_pipeline.predict(
    X_test
)

smote_precision = precision_score(
    y_test,
    smote_predictions
)

smote_recall = recall_score(
    y_test,
    smote_predictions
)

smote_f1 = f1_score(
    y_test,
    smote_predictions
)


# ------------------------------------------------------------
# COMPARISON TABLE
# ------------------------------------------------------------

imbalance_comparison = pd.DataFrame(
    {
        "Strategy": [
            "Baseline",
            "Class Weight Balanced",
            "SMOTE",
        ],
        "Precision": [
            baseline_precision,
            balanced_precision,
            smote_precision,
        ],
        "Recall": [
            baseline_recall,
            balanced_recall,
            smote_recall,
        ],
        "F1": [
            baseline_f1,
            balanced_f1,
            smote_f1,
        ],
    }
)

print("\n" + "=" * 60)
print("IMBALANCE STRATEGY RESULTS")
print("=" * 60)

print(
    imbalance_comparison.round(4)
    .to_string(index=False)
)


# ------------------------------------------------------------
# AUTOMATIC CONCLUSION
# ------------------------------------------------------------

best_index = imbalance_comparison[
    "F1"
].idxmax()

best_strategy = imbalance_comparison.loc[
    best_index,
    "Strategy"
]

best_f1 = imbalance_comparison.loc[
    best_index,
    "F1"
]

print("\nIMBALANCE HANDLING CONCLUSION")

print(
    f"{best_strategy} produced the highest "
    f"test F1 score ({best_f1:.4f}) among "
    "the three imbalance strategies."
)

print(
    "SMOTE was applied only to the training data "
    "inside the imbalanced-learn pipeline. "
    "The test set remained untouched, preventing "
    "data leakage."
)
# ==========================================================
# TASK 12 - RANDOM FOREST GRIDSEARCHCV + OOB SCORE
# ==========================================================

print("\n" + "=" * 60)
print("RANDOM FOREST HYPERPARAMETER TUNING")
print("=" * 60)

rf_tuning_pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "classifier",
            RandomForestClassifier(
                random_state=42,
                oob_score=True
            )
        ),
    ]
)

rf_param_grid = {
    "classifier__n_estimators": [
        50,
        100,
        200
    ],

    "classifier__max_depth": [
        None,
        5,
        10
    ],

    "classifier__max_features": [
        "sqrt",
        "log2",
        None
    ],
}

grid_search = GridSearchCV(
    estimator=rf_tuning_pipeline,
    param_grid=rf_param_grid,
    cv=5,
    scoring="f1",
    n_jobs=-1
)

# Grid search uses TRAINING DATA ONLY
grid_search.fit(
    X_train,
    y_train
)

print("\nBest parameters:")
print(
    grid_search.best_params_
)

print(
    f"\nBest cross-validation F1: "
    f"{grid_search.best_score_:.4f}"
)


# ==========================================================
# BEST RANDOM FOREST + OOB SCORE
# ==========================================================

best_rf_pipeline = (
    grid_search.best_estimator_
)

best_rf_classifier = (
    best_rf_pipeline.named_steps[
        "classifier"
    ]
)

oob_score = (
    best_rf_classifier.oob_score_
)

print(
    f"\nBest Random Forest OOB Score: "
    f"{oob_score:.4f}"
)


# ==========================================================
# TEST-SET EVALUATION
# ==========================================================

tuned_pred = best_rf_pipeline.predict(
    X_test
)

tuned_probability = (
    best_rf_pipeline.predict_proba(
        X_test
    )[:, 1]
)

tuned_accuracy = accuracy_score(
    y_test,
    tuned_pred
)

tuned_precision = precision_score(
    y_test,
    tuned_pred
)

tuned_recall = recall_score(
    y_test,
    tuned_pred
)

tuned_f1 = f1_score(
    y_test,
    tuned_pred
)

tuned_auc = roc_auc_score(
    y_test,
    tuned_probability
)

print("\nTUNED RANDOM FOREST TEST RESULTS")

print(
    f"Accuracy : {tuned_accuracy:.4f}"
)

print(
    f"Precision: {tuned_precision:.4f}"
)

print(
    f"Recall   : {tuned_recall:.4f}"
)

print(
    f"F1 Score : {tuned_f1:.4f}"
)

print(
    f"ROC-AUC  : {tuned_auc:.4f}"
)

print("\nConfusion Matrix:")

tuned_cm = confusion_matrix(
    y_test,
    tuned_pred
)

print(tuned_cm)
# ==========================================================
# TASK 13 - REGRESSION SIDE-TASK
# Predict fare using multivariate linear regression
# ==========================================================

print("\n" + "=" * 60)
print("MULTIVARIATE LINEAR REGRESSION - FARE PREDICTION")
print("=" * 60)


# ----------------------------------------------------------
# Regression features and target
# ----------------------------------------------------------

regression_features = [
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "embarked",
]

regression_target = "fare"

X_reg = df[regression_features].copy()
y_reg = df[regression_target].copy()


# ----------------------------------------------------------
# Train/test split
# ----------------------------------------------------------
# This is a regression task, so stratification is not used.
# ----------------------------------------------------------

X_reg_train, X_reg_test, y_reg_train, y_reg_test = (
    train_test_split(
        X_reg,
        y_reg,
        test_size=0.20,
        random_state=42
    )
)


# ----------------------------------------------------------
# Regression preprocessing
# ----------------------------------------------------------

reg_numeric_features = [
    "pclass",
    "age",
    "sibsp",
    "parch",
]

reg_categorical_features = [
    "sex",
    "embarked",
]

reg_numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
    ]
)

reg_categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        ),
    ]
)

reg_preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            reg_numeric_pipeline,
            reg_numeric_features
        ),
        (
            "categorical",
            reg_categorical_pipeline,
            reg_categorical_features
        ),
    ]
)


# ----------------------------------------------------------
# Complete regression pipeline
# ----------------------------------------------------------

regression_pipeline = Pipeline(
    steps=[
        (
            "preprocessor",
            reg_preprocessor
        ),
        (
            "regressor",
            LinearRegression()
        ),
    ]
)

regression_pipeline.fit(
    X_reg_train,
    y_reg_train
)

fare_predictions = regression_pipeline.predict(
    X_reg_test
)


# ----------------------------------------------------------
# Regression metrics
# ----------------------------------------------------------

reg_mae = mean_absolute_error(
    y_reg_test,
    fare_predictions
)

reg_rmse = mean_squared_error(
    y_reg_test,
    fare_predictions
) ** 0.5

reg_r2 = r2_score(
    y_reg_test,
    fare_predictions
)


# ----------------------------------------------------------
# Adjusted R-squared
# ----------------------------------------------------------

n = len(y_reg_test)

# Number of transformed predictor columns
reg_feature_count = len(
    regression_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

reg_adjusted_r2 = (
    1
    - (1 - reg_r2)
    * (n - 1)
    / (n - reg_feature_count - 1)
)


print("\nREGRESSION METRICS")

print(
    f"MAE         : {reg_mae:.4f}"
)

print(
    f"RMSE        : {reg_rmse:.4f}"
)

print(
    f"R²          : {reg_r2:.4f}"
)

print(
    f"Adjusted R² : {reg_adjusted_r2:.4f}"
)


# ----------------------------------------------------------
# Residual plot
# ----------------------------------------------------------

residuals = (
    y_reg_test
    - fare_predictions
)

plt.figure(
    figsize=(9, 6)
)

plt.scatter(
    fare_predictions,
    residuals,
    alpha=0.7
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel(
    "Predicted Fare"
)

plt.ylabel(
    "Residual"
)

plt.title(
    "Residual Plot - Fare Prediction"
)

plt.tight_layout()

plt.savefig(
    CHARTS_DIR
    / "fare_regression_residuals.png"
)

plt.show()


# ----------------------------------------------------------
# Simple heteroscedasticity diagnostic
# ----------------------------------------------------------

absolute_residual_correlation = (
    pd.Series(abs(residuals))
    .corr(
        pd.Series(
            fare_predictions
        )
    )
)

print(
    "\nAbsolute residual vs prediction correlation: "
    f"{absolute_residual_correlation:.4f}"
)

if abs(
    absolute_residual_correlation
) > 0.30:

    heteroscedasticity_conclusion = (
        "The residual spread appears to change "
        "with predicted fare, suggesting evidence "
        "of heteroscedasticity."
    )

else:

    heteroscedasticity_conclusion = (
        "The residuals do not show a strong systematic "
        "change in spread with predicted fare, so there "
        "is no strong evidence of heteroscedasticity "
        "from this exploratory check."
    )

print(
    "\nHETEROSCEDASTICITY CONCLUSION:"
)

print(
    heteroscedasticity_conclusion
)
# ==========================================================
# TASK 14 - FINAL MODEL COMPARISON AND RECOMMENDATION
# ==========================================================

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

# Classification metrics are kept as their own metric group.
classification_comparison = results_df[
    [
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC_AUC",
    ]
].copy()

print("\nCLASSIFICATION METRICS")
print(
    classification_comparison
    .round(4)
    .to_string(index=False)
)

# Regression metrics are a separate metric group because
# they are not directly comparable with classification metrics.
regression_comparison = pd.DataFrame(
    {
        "Model": [
            "Linear Regression - Fare"
        ],
        "MAE": [
            reg_mae
        ],
        "RMSE": [
            reg_rmse
        ],
        "R2": [
            reg_r2
        ],
        "Adjusted_R2": [
            reg_adjusted_r2
        ],
    }
)

print("\nREGRESSION METRICS")
print(
    regression_comparison
    .round(4)
    .to_string(index=False)
)

print("\nFINAL CLASSIFIER RECOMMENDATION")

print(
    "I would deploy the baseline Random Forest classifier. "
    "It achieved the highest accuracy (0.8156), highest recall "
    "(0.6957), and highest F1 score (0.7442) among the three "
    "baseline classifiers."
)

print(
    "Logistic Regression achieved the highest ROC-AUC "
    "(0.8437), showing strong ranking ability, but its F1 "
    "score (0.7244) was lower than Random Forest."
)

print(
    "The Decision Tree achieved the highest precision "
    "(0.8636), but its recall was only 0.5507, meaning it "
    "missed substantially more survivors."
)

print(
    "Therefore, Random Forest provides the best overall "
    "balance of predictive accuracy, survivor recall, and "
    "F1 performance for this classification task."
)
# ==========================================================
# TASK 15 - SAVE AND RELOAD COMPLETE BEST PIPELINE
# ==========================================================

print("\n" + "=" * 60)
print("SAVE AND RELOAD BEST COMPLETE PIPELINE")
print("=" * 60)

MODEL_PATH = (
    ANALYTICS_DIR
    / "best_titanic_pipeline.joblib"
)

# The baseline Random Forest had the best test F1 score.
# This object contains BOTH:
#   1. preprocessing
#   2. trained Random Forest classifier
best_complete_pipeline = trained_models[
    "Random Forest"
]

joblib.dump(
    best_complete_pipeline,
    MODEL_PATH
)

print(
    f"\nComplete pipeline saved to:\n{MODEL_PATH}"
)


# ----------------------------------------------------------
# Reload the saved pipeline
# ----------------------------------------------------------

reloaded_pipeline = joblib.load(
    MODEL_PATH
)

print("\nPipeline successfully reloaded.")


# ----------------------------------------------------------
# Test on RAW, unpreprocessed input
# ----------------------------------------------------------

raw_sample = X_test.head(5).copy()

print("\nRaw sample input:")
print(
    raw_sample.to_string(
        index=False
    )
)

original_predictions = (
    best_complete_pipeline.predict(
        raw_sample
    )
)

reloaded_predictions = (
    reloaded_pipeline.predict(
        raw_sample
    )
)

print(
    "\nPredictions from original pipeline:"
)

print(
    original_predictions
)

print(
    "\nPredictions from reloaded pipeline:"
)

print(
    reloaded_predictions
)


# Verify that save/reload preserved behavior
predictions_match = (
    original_predictions
    == reloaded_predictions
).all()

print(
    "\nDo original and reloaded "
    "predictions match?",
    predictions_match
)

if not predictions_match:
    raise AssertionError(
        "Reloaded pipeline predictions "
        "do not match original pipeline."
    )

print(
    "\nThe saved artifact is a complete "
    "end-to-end pipeline containing preprocessing "
    "and the trained Random Forest estimator. "
    "It accepts raw, unpreprocessed input."
)