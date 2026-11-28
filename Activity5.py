"""Streamlit app for crime-risk classification and crime-count regression."""

import math

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


CLASSIFICATION = "Classification - Crime Risk Level"
REGRESSION = "Regression - Crime Counts"


def guess_target_column(columns: list[str], problem: str) -> str:
    """Choose a likely target column, falling back to the first CSV column."""
    if problem == CLASSIFICATION:
        candidates = {"risk level", "crime risk level", "risk", "risk category"}
    else:
        candidates = {"crime count", "crime counts", "crime_count", "count"}

    for column in columns:
        normalized = column.strip().lower().replace("_", " ")
        if normalized in candidates:
            return column
    return columns[0]


def make_preprocessor(
    numeric_features: list[str], categorical_features: list[str]
) -> ColumnTransformer:
    """Impute numeric/categorical columns and one-hot encode categories."""
    transformers = []
    if numeric_features:
        transformers.append(
            ("numeric", SimpleImputer(strategy="median"), numeric_features)
        )
    if categorical_features:
        categorical_pipeline = make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical_features)
        )
    return ColumnTransformer(transformers=transformers)


st.set_page_config(page_title="Crime Analysis: ML Evaluation", layout="wide")
st.title("Crime Analysis: ML Performance Evaluation")
st.write(
    "Upload a crime-data CSV to evaluate crime-risk classification or crime-count "
    "regression. The target column is selected separately for each task."
)

uploaded_file = st.file_uploader("Upload your crime dataset (CSV)", type=["csv"])
if uploaded_file is None:
    st.info("Upload a CSV file to begin.")
    st.stop()

try:
    data = pd.read_csv(uploaded_file)
except (
    pd.errors.EmptyDataError,
    pd.errors.ParserError,
    UnicodeDecodeError,
    ValueError,
) as error:
    st.error(f"Could not read the CSV file: {error}")
    st.stop()

if data.empty or len(data.columns) == 0:
    st.error("The uploaded CSV has no data columns or rows.")
    st.stop()

data = data.replace(r"^\s*$", np.nan, regex=True)
st.subheader("1. Dataset preview")
st.write(f"Rows: **{len(data)}** | Columns: **{len(data.columns)}**")
st.dataframe(data.head(), width="stretch")

problem = st.selectbox("Choose a crime-analysis problem", [CLASSIFICATION, REGRESSION])
target_column = st.selectbox(
    "Choose the target column",
    options=data.columns.tolist(),
    index=data.columns.get_loc(guess_target_column(data.columns.tolist(), problem)),
)

st.subheader("2. Prepare the data")
if problem == CLASSIFICATION:
    st.write(
        "Predict a categorical crime-risk level (for example, low, medium, or high)."
    )
    target_values = data[target_column]
    valid_target = target_values.notna()
    y = target_values.loc[valid_target].astype(str)
else:
    st.write("Predict a numeric crime count.")
    numeric_target = pd.to_numeric(data[target_column], errors="coerce")
    valid_target = numeric_target.notna()
    invalid_targets = int((~valid_target).sum())
    if invalid_targets:
        st.warning(
            f"Excluded {invalid_targets} row(s) with missing or non-numeric "
            "crime-count targets."
        )
    y = numeric_target.loc[valid_target]

target_column_names = {
    "risk level",
    "crime risk level",
    "risk",
    "risk category",
    "crime count",
    "crime counts",
    "count",
}
other_target_columns = [
    column
    for column in data.columns
    if column != target_column
    and column.strip().lower().replace("_", " ") in target_column_names
]
usable_data = data.loc[valid_target].drop(
    columns=[target_column, *other_target_columns]
)
if other_target_columns:
    st.caption(
        "Excluded other target-like columns from the input features to avoid "
        "target leakage: " + ", ".join(other_target_columns)
    )
fully_missing = usable_data.columns[usable_data.isna().all()].tolist()
if fully_missing:
    st.warning(
        "Excluded feature columns that contain no values: "
        + ", ".join(fully_missing)
    )
    usable_data = usable_data.drop(columns=fully_missing)

if usable_data.empty:
    st.error("No usable feature columns remain after excluding the target.")
    st.stop()

st.write(
    f"Rows used: **{len(usable_data)}**. Missing feature values are imputed "
    "using the training data: median for numeric columns and most frequent "
    "value for categorical columns. Categorical features are one-hot encoded."
)
selected_features = st.multiselect(
    "Select input features",
    options=usable_data.columns.tolist(),
    default=usable_data.columns.tolist(),
)
if not selected_features:
    st.warning("Select at least one input feature.")
    st.stop()

X = usable_data[selected_features]
numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = [
    column for column in selected_features if column not in numeric_features
]

st.subheader("3. Train and evaluate")
if problem == CLASSIFICATION:
    class_counts = y.value_counts()
    class_count = len(class_counts)
    test_rows = math.ceil(len(y) * 0.2)
    train_rows = len(y) - test_rows
    if class_count < 2:
        st.error("Classification requires at least two distinct risk-level classes.")
        st.stop()
    if (class_counts < 2).any():
        st.error(
            "Each risk-level class needs at least two rows for a stratified "
            "train/test split."
        )
        st.stop()
    if test_rows < class_count or train_rows < class_count:
        st.error(
            "There are too many risk-level classes for an 80/20 split. "
            "Add more rows or combine rare classes."
        )
        st.stop()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    estimator = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )
else:
    if len(y) < 5:
        st.error("Regression requires at least five rows with valid crime counts.")
        st.stop()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )
    estimator = RandomForestRegressor(n_estimators=200, random_state=42)

preprocessor = make_preprocessor(numeric_features, categorical_features)
model = make_pipeline(preprocessor, estimator)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
st.write(
    f"Training rows: **{len(X_train)}** | Testing rows: **{len(X_test)}**"
)

if problem == CLASSIFICATION:
    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Accuracy", f"{accuracy_score(y_test, predictions):.3f}"
    )
    metric_columns[1].metric(
        "Precision (weighted)",
        f"{precision_score(y_test, predictions, average='weighted', zero_division=0):.3f}",
    )
    metric_columns[2].metric(
        "Recall (weighted)",
        f"{recall_score(y_test, predictions, average='weighted', zero_division=0):.3f}",
    )
    metric_columns[3].metric(
        "F1-score (weighted)",
        f"{f1_score(y_test, predictions, average='weighted', zero_division=0):.3f}",
    )

    class_labels = model.classes_
    matrix = confusion_matrix(y_test, predictions, labels=class_labels)
    st.write("Confusion matrix (rows = actual, columns = predicted):")
    st.dataframe(
        pd.DataFrame(matrix, index=class_labels, columns=class_labels),
        width="stretch",
    )
else:
    mse = mean_squared_error(y_test, predictions)
    metric_columns = st.columns(4)
    metric_columns[0].metric(
        "Mean Absolute Error (MAE)",
        f"{mean_absolute_error(y_test, predictions):.3f}",
    )
    metric_columns[1].metric("Mean Squared Error (MSE)", f"{mse:.3f}")
    metric_columns[2].metric(
        "Root Mean Squared Error (RMSE)", f"{np.sqrt(mse):.3f}"
    )
    metric_columns[3].metric("R-squared", f"{r2_score(y_test, predictions):.3f}")

st.subheader("4. Sample predictions")
results = pd.DataFrame(
    {
        "Actual": y_test.reset_index(drop=True),
        "Predicted": pd.Series(predictions),
    }
)
st.dataframe(results.head(10), width="stretch")
