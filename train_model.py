"""
Activity 6: Model Training & Serialization Script
Course: Artificial Intelligence 6.0
Topic: Turning ML Models into Apps Using Streamlit

This script:
1. Loads the crime dataset (from Activity 5).
2. Builds machine learning pipelines (Preprocessing + Scikit-Learn Model).
3. Trains a Classification model (predicting Crime Risk Level: Low, Medium, High).
4. Trains a Regression model (predicting Crime Counts).
5. Evaluates model performance.
6. Serializes and saves the trained models using joblib.dump():
   - 'model.pkl' (Default classification model as required by the lab instructions)
   - 'classification_model.pkl'
   - 'regression_model.pkl'
"""

import os
import joblib
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

def find_dataset():
    """Locate the dataset file."""
    candidate_paths = [
        os.path.join(os.path.dirname(__file__), "crime_sample_synthetic.csv"),
        os.path.join(os.path.dirname(__file__), "Activity 5", "crime_sample_synthetic.csv"),
        r"C:\Harold_File\Activity 5\crime_sample_synthetic.csv",
        r"C:\Harold_File\crime_sample_synthetic.csv",
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("Could not find crime_sample_synthetic.csv in Harold_File or Activity 5.")


def train_and_save_models():
    print("=" * 65)
    print("AI 6.0: Training & Exporting Machine Learning Models for Streamlit")
    print("=" * 65)

    data_path = find_dataset()
    print(f"[1] Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)
    print(f"    Rows: {len(df)}, Columns: {len(df.columns)}")

    numeric_cols = [
        "month",
        "population_density_index",
        "prior_30_day_incidents",
        "patrol_hours",
    ]
    categorical_cols = [
        "district",
        "location_type",
        "time_of_day",
        "day_type",
    ]

    print(f"[2] Defining preprocessing pipelines:")
    print(f"    Numeric features:     {numeric_cols} (Median Imputation)")
    print(f"    Categorical features: {categorical_cols} (Most-Frequent Imputation + One-Hot Encoding)")

    numeric_transformer = SimpleImputer(strategy="median")
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

    X = df[numeric_cols + categorical_cols]

    # -------------------------------------------------------------
    # 1. Classification Model: Risk Level
    # -------------------------------------------------------------
    print("\n[3] Training Classification Model (Target: 'risk_level')...")
    y_cls = df["risk_level"]
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X, y_cls, test_size=0.2, random_state=42, stratify=y_cls
    )

    clf_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    clf_model.fit(X_train_c, y_train_c)
    cls_preds = clf_model.predict(X_test_c)
    cls_acc = accuracy_score(y_test_c, cls_preds)
    print(f"    [+] Classification Test Accuracy: {cls_acc * 100:.2f}%")
    print("    Classification Report:")
    print(classification_report(y_test_c, cls_preds, zero_division=0))

    # -------------------------------------------------------------
    # 2. Regression Model: Crime Count
    # -------------------------------------------------------------
    print("[4] Training Regression Model (Target: 'crime_count')...")
    y_reg = df["crime_count"]
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
        X, y_reg, test_size=0.2, random_state=42
    )

    reg_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=150,
                    random_state=42,
                ),
            ),
        ]
    )

    reg_model.fit(X_train_r, y_train_r)
    reg_preds = reg_model.predict(X_test_r)
    r2 = r2_score(y_test_r, reg_preds)
    mae = mean_absolute_error(y_test_r, reg_preds)
    rmse = np.sqrt(mean_squared_error(y_test_r, reg_preds))
    print(f"    [+] Regression R2 Score: {r2:.4f}")
    print(f"    [+] Mean Absolute Error (MAE): {mae:.4f}")
    print(f"    [+] Root Mean Squared Error (RMSE): {rmse:.4f}")

    # -------------------------------------------------------------
    # 3. Save Models with joblib.dump()
    # -------------------------------------------------------------
    output_dir = os.path.dirname(__file__) or "."
    model_pkl_path = os.path.join(output_dir, "model.pkl")
    clf_pkl_path = os.path.join(output_dir, "classification_model.pkl")
    reg_pkl_path = os.path.join(output_dir, "regression_model.pkl")

    print(f"\n[5] Serializing and saving models using joblib:")
    joblib.dump(clf_model, model_pkl_path)
    print(f"    [✓] Saved: {model_pkl_path} (Required by Lab Instructions)")

    joblib.dump(clf_model, clf_pkl_path)
    print(f"    [✓] Saved: {clf_pkl_path}")

    joblib.dump(reg_model, reg_pkl_path)
    print(f"    [✓] Saved: {reg_pkl_path}")

    print("\n" + "=" * 65)
    print("SUCCESS: Model preparation complete! You can now launch Streamlit:")
    print("    streamlit run app.py")
    print("    streamlit run \"Activity 6.py\"")
    print("=" * 65)


if __name__ == "__main__":
    train_and_save_models()
