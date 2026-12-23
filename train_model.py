
import os
import joblib
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    mean_absolute_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

DATA_PATH = "data/hour.csv"
CUTOFF = 100
RANDOM_STATE = 42

os.makedirs("model", exist_ok=True)

print("\n========== BIKE RENTAL PREDICTION ==========")

df = pd.read_csv(DATA_PATH)

print("\nOriginal dataset shape:", df.shape)

# --------------------------------------------------
# 2. PANDAS INVESTIGATION
# --------------------------------------------------

print("\n========== DATASET INFORMATION ==========")
df.info()

print("\nMissing values:")
print(df.isna().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nStatistical summary:")
print(df.describe())

before_cleaning = len(df)

# Remove only exact duplicate rows.
df = df.drop_duplicates().copy()

after_cleaning = len(df)

print("\nRows before cleaning:", before_cleaning)
print("Rows after cleaning:", after_cleaning)
print("Rows removed:", before_cleaning - after_cleaning)

# --------------------------------------------------
# 3. FEATURE SELECTION
# --------------------------------------------------

FEATURES = [
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
    "temp",
    "atemp",
    "hum",
    "windspeed"
]

TARGET = "cnt"

X = df[FEATURES].copy()
y_regression = df[TARGET].copy()

# Classification target:
# 1 = 100 or more rentals
# 0 = fewer than 100 rentals

y_classification = (y_regression >= CUTOFF).astype(int)

print("\n========== CLASS DISTRIBUTION ==========")
print(y_classification.value_counts().sort_index())

print("\nClass percentages:")
print(y_classification.value_counts(normalize=True) * 100)

print("\nAverage rentals by hour:")
print(df.groupby("hr")["cnt"].mean().round(2))

print("\nAverage rentals by weather:")
print(df.groupby("weathersit")["cnt"].mean().round(2))

# --------------------------------------------------
# 4. CHRONOLOGICAL DATA SPLIT
# --------------------------------------------------

# Dataset is ordered by time.
# First 60% = Training
# Next 20% = Validation
# Final 20% = Testing

n = len(df)

train_end = int(n * 0.60)
validation_end = int(n * 0.80)

X_train = X.iloc[:train_end]
X_val = X.iloc[train_end:validation_end]
X_test = X.iloc[validation_end:]

y_train_reg = y_regression.iloc[:train_end]
y_val_reg = y_regression.iloc[train_end:validation_end]
y_test_reg = y_regression.iloc[validation_end:]

y_train_cls = y_classification.iloc[:train_end]
y_val_cls = y_classification.iloc[train_end:validation_end]
y_test_cls = y_classification.iloc[validation_end:]

for name, labels in [
    ("Training", y_train_cls),
    ("Validation", y_val_cls),
    ("Testing", y_test_cls)
]:
    print(f"\n{name} class distribution:")
    print(labels.value_counts().sort_index())

    if labels.nunique() != 2:
        raise ValueError(
            f"Both classes must occur in {name} data. "
            "Check the dataset split or cutoff."
        )

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))

# --------------------------------------------------
# 5. REGRESSION MODEL
# --------------------------------------------------

regression_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", LinearRegression())
])

regression_pipeline.fit(X_train, y_train_reg)

reg_predictions = regression_pipeline.predict(X_val)

reg_mae = mean_absolute_error(
    y_val_reg,
    reg_predictions
)

# Median baseline
median_value = y_train_reg.median()

baseline_predictions = np.full(
    len(y_val_reg),
    median_value
)

baseline_mae = mean_absolute_error(
    y_val_reg,
    baseline_predictions
)

print("\n========== REGRESSION RESULTS ==========")
print("Baseline median prediction:", round(median_value, 2))
print("Baseline MAE:", round(baseline_mae, 2), "rentals")
print("Linear Regression MAE:", round(reg_mae, 2), "rentals")

# --------------------------------------------------
# 6. CLASSIFICATION MODELS
# --------------------------------------------------

def create_pipeline(model, scale=False):

    steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale:
        steps.append(("scaler", StandardScaler()))

    steps.append(("model", model))

    return Pipeline(steps)


classifiers = {
    "Logistic Regression": create_pipeline(
        LogisticRegression(max_iter=2000),
        scale=True
    ),

    "Decision Tree": create_pipeline(
        DecisionTreeClassifier(
            max_depth=10,
            random_state=RANDOM_STATE
        )
    ),

    "Random Forest": create_pipeline(
        RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    ),

    "Support Vector Machine": create_pipeline(
        SVC(kernel="rbf", C=1.0),
        scale=True
    )
}

results = []

print("\n========== CLASSIFIER COMPARISON ==========")

for name, model in classifiers.items():

    model.fit(X_train, y_train_cls)

    predictions = model.predict(X_val)

    recall = recall_score(
        y_val_cls,
        predictions,
        zero_division=0
    )

    precision = precision_score(
        y_val_cls,
        predictions,
        zero_division=0
    )

    accuracy = accuracy_score(
        y_val_cls,
        predictions
    )

    f1 = f1_score(
        y_val_cls,
        predictions,
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

results_df = pd.DataFrame(results)

print(results_df.to_string(index=False))

# Select highest recall.
# Precision is used as a tie-breaker.
results_df = results_df.sort_values(
    by=["Recall", "Precision"],
    ascending=False
)

best_model_name = results_df.iloc[0]["Model"]

print("\nSelected classifier:", best_model_name)

# --------------------------------------------------
# 7. FINAL TEST EVALUATION
# --------------------------------------------------

# Retrain using training + validation data.
# Test data remains untouched until final evaluation.

X_train_val = pd.concat([X_train, X_val])
y_train_val_reg = pd.concat([y_train_reg, y_val_reg])
y_train_val_cls = pd.concat([y_train_cls, y_val_cls])

final_regression = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", LinearRegression())
])

final_regression.fit(
    X_train_val,
    y_train_val_reg
)

final_reg_predictions = final_regression.predict(X_test)

test_mae = mean_absolute_error(
    y_test_reg,
    final_reg_predictions
)

# Final selected classifier
final_classifier = classifiers[best_model_name]

final_classifier.fit(
    X_train_val,
    y_train_val_cls
)

test_predictions = final_classifier.predict(X_test)

test_accuracy = accuracy_score(
    y_test_cls,
    test_predictions
)

test_precision = precision_score(
    y_test_cls,
    test_predictions,
    zero_division=0
)

test_recall = recall_score(
    y_test_cls,
    test_predictions,
    zero_division=0
)

test_f1 = f1_score(
    y_test_cls,
    test_predictions,
    zero_division=0
)

cm = confusion_matrix(
    y_test_cls,
    test_predictions,
    labels=[0, 1]
)

print("\n========== FINAL TEST RESULTS ==========")

print("Regression Test MAE:", round(test_mae, 2), "rentals")

print("Classification Model:", best_model_name)
print("Accuracy:", round(test_accuracy, 4))
print("Precision:", round(test_precision, 4))
print("Recall:", round(test_recall, 4))
print("F1 Score:", round(test_f1, 4))

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test_cls,
    test_predictions,
    zero_division=0
))

# --------------------------------------------------
# 8. SAVE BOTH PIPELINES AND METADATA
# --------------------------------------------------

model_bundle = {
    "regression_pipeline": final_regression,
    "classifier_pipeline": final_classifier,
    "classifier_name": best_model_name,
    "features": FEATURES,
    "target": TARGET,
    "cutoff": CUTOFF,
    "class_labels": {
        0: "Below 100 rentals",
        1: "High demand: 100 or more rentals"
    },
    "units": "bicycle rentals per hour",
    "test_mae": test_mae,
    "test_confusion_matrix": cm,
    "validation_results": results_df.to_dict(orient="records")
}

joblib.dump(model_bundle, "model/models.joblib")

print("\nModels successfully saved!")
print("Location: model/models.joblib")

print("\n========== TRAINING COMPLETED ==========")
