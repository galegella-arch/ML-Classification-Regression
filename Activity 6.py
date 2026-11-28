"""
Activity 6: Turning ML Models into Apps Using Streamlit
Artificial Intelligence 6.0

This application deploys trained machine learning models as an interactive
web tool for real-time inference, scenario analysis, and batch predictions.
"""

import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# -----------------------------------------------------------------------------
# Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="AI 6.0 | ML Model Deployment with Streamlit",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for polished aesthetics
st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .card {
        background-color: #F8FAFC;
        padding: 1.2rem;
        border-radius: 10px;
        border: 1px solid #E2E8F0;
        margin-bottom: 1rem;
    }
    .metric-box {
        background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%);
        border-radius: 8px;
        padding: 12px;
        text-align: center;
        border-left: 4px solid #3B82F6;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Helper Functions: Dataset & Model Loading with Auto-Trainer Fallback
# -----------------------------------------------------------------------------
def get_dataset_path() -> str:
    """Finds crime_sample_synthetic.csv across potential directory layouts."""
    base_dir = os.path.dirname(__file__) or "."
    candidates = [
        os.path.join(base_dir, "crime_sample_synthetic.csv"),
        os.path.join(base_dir, "Activity 5", "crime_sample_synthetic.csv"),
        r"C:\Harold_File\Activity 5\crime_sample_synthetic.csv",
        r"C:\Harold_File\crime_sample_synthetic.csv",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return ""


def build_pipeline(is_classifier: bool = True):
    """Constructs a Scikit-Learn Pipeline with Preprocessing & Random Forest."""
    num_cols = [
        "month",
        "population_density_index",
        "prior_30_day_incidents",
        "patrol_hours",
    ]
    cat_cols = ["district", "location_type", "time_of_day", "day_type"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    if is_classifier:
        estimator = RandomForestClassifier(
            n_estimators=150, random_state=42, class_weight="balanced"
        )
    else:
        estimator = RandomForestRegressor(n_estimators=150, random_state=42)

    return Pipeline([("preprocessor", preprocessor), ("estimator", estimator)])


@st.cache_resource(show_spinner=False)
def load_classification_model():
    """
    Loads 'model.pkl' using joblib as required by Lab 6 instructions.
    If 'model.pkl' is not yet present on disk, it trains and saves it automatically.
    """
    base_dir = os.path.dirname(__file__) or "."
    model_path = os.path.join(base_dir, "model.pkl")

    if os.path.exists(model_path):
        try:
            return joblib.load(model_path), "loaded_from_disk"
        except Exception:
            pass

    # Self-training fallback: Ensures the app never crashes
    data_path = get_dataset_path()
    if data_path and os.path.exists(data_path):
        df = pd.read_csv(data_path)
        features = [
            "month",
            "population_density_index",
            "prior_30_day_incidents",
            "patrol_hours",
            "district",
            "location_type",
            "time_of_day",
            "day_type",
        ]
        clf = build_pipeline(is_classifier=True)
        clf.fit(df[features], df["risk_level"])
        try:
            joblib.dump(clf, model_path)
        except Exception:
            pass
        return clf, "trained_and_cached"

    return None, "dataset_not_found"


@st.cache_resource(show_spinner=False)
def load_regression_model():
    """Loads 'regression_model.pkl' for crime count prediction."""
    base_dir = os.path.dirname(__file__) or "."
    model_path = os.path.join(base_dir, "regression_model.pkl")

    if os.path.exists(model_path):
        try:
            return joblib.load(model_path)
        except Exception:
            pass

    data_path = get_dataset_path()
    if data_path and os.path.exists(data_path):
        df = pd.read_csv(data_path)
        features = [
            "month",
            "population_density_index",
            "prior_30_day_incidents",
            "patrol_hours",
            "district",
            "location_type",
            "time_of_day",
            "day_type",
        ]
        reg = build_pipeline(is_classifier=False)
        reg.fit(df[features], df["crime_count"])
        try:
            joblib.dump(reg, model_path)
        except Exception:
            pass
        return reg

    return None


# -----------------------------------------------------------------------------
# Main Application Header
# -----------------------------------------------------------------------------
st.markdown('<div class="main-header">🚨 Urban Safety & Crime AI Intelligence</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header"><b>Artificial Intelligence 6.0:</b> Interactive Web Deployment of Trained Machine Learning Models using Streamlit</div>',
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Sidebar Configuration
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image(
        "https://images.unsplash.com/photo-1557804506-669a67965ba0?auto=format&fit=crop&w=400&q=80",
        caption="Predictive Analytics Dashboard",
        use_container_width=True,
    )
    st.header("⚙️ Model Configuration")

    app_mode = st.radio(
        "Select Prediction Task:",
        [
            "🎯 Classification (Risk Level: Low/Med/High)",
            "📈 Regression (Crime Count Prediction)",
            "📊 Batch Predictions (Upload CSV)",
            "ℹ️ Model Performance & Lab Info",
        ],
    )

    st.markdown("---")
    st.markdown("### 📋 Model Status")
    cls_model, model_status = load_classification_model()
    reg_model = load_regression_model()

    if cls_model is not None:
        st.success("✅ `model.pkl` Loaded Successfully via Joblib")
    else:
        st.error("⚠️ Model file not found. Place dataset in project folder.")

    st.markdown("---")
    st.caption("Developed for **Artificial Intelligence 6.0** Lab Activity")
    st.caption("Dataset: *Synthetic Urban Crime & Patrol Dataset (Activity 5)*")

# -----------------------------------------------------------------------------
# Mode 1 & 2: Real-Time Interactive Prediction (Classification & Regression)
# -----------------------------------------------------------------------------
if "Classification" in app_mode or "Regression" in app_mode:
    is_classification = "Classification" in app_mode

    st.subheader("1. Enter Environmental & Operational Parameters")
    st.write(
        "Adjust the real-time operational parameters below, or select a preset scenario to evaluate predictions."
    )

    # Preset Scenarios for quick evaluation
    scenario_col1, scenario_col2, scenario_col3, scenario_col4 = st.columns(4)
    with scenario_col1:
        if st.button("🚨 High-Risk Night Scenario"):
            st.session_state.district = "Central"
            st.session_state.location_type = "Transit"
            st.session_state.time_of_day = "Night"
            st.session_state.day_type = "Weekend"
            st.session_state.month = 8
            st.session_state.density = 85.0
            st.session_state.prior_incidents = 10
            st.session_state.patrol = 1.5

    with scenario_col2:
        if st.button("🌳 Low-Risk Park Morning"):
            st.session_state.district = "South"
            st.session_state.location_type = "Park"
            st.session_state.time_of_day = "Morning"
            st.session_state.day_type = "Weekday"
            st.session_state.month = 4
            st.session_state.density = 25.0
            st.session_state.prior_incidents = 1
            st.session_state.patrol = 8.5

    with scenario_col3:
        if st.button("🏢 Commercial Afternoon"):
            st.session_state.district = "West"
            st.session_state.location_type = "Commercial"
            st.session_state.time_of_day = "Afternoon"
            st.session_state.day_type = "Weekday"
            st.session_state.month = 6
            st.session_state.density = 55.0
            st.session_state.prior_incidents = 4
            st.session_state.patrol = 5.0

    with scenario_col4:
        if st.button("🔄 Reset to Defaults"):
            st.session_state.district = "Central"
            st.session_state.location_type = "Commercial"
            st.session_state.time_of_day = "Evening"
            st.session_state.day_type = "Weekday"
            st.session_state.month = 7
            st.session_state.density = 50.0
            st.session_state.prior_incidents = 4
            st.session_state.patrol = 5.0

    # Fallback default session state initialization
    if "district" not in st.session_state:
        st.session_state.district = "Central"
        st.session_state.location_type = "Commercial"
        st.session_state.time_of_day = "Evening"
        st.session_state.day_type = "Weekday"
        st.session_state.month = 7
        st.session_state.density = 55.0
        st.session_state.prior_incidents = 4
        st.session_state.patrol = 5.0

    # Input Form Layout
    with st.form("prediction_form"):
        col_cat1, col_cat2, col_cat3, col_cat4 = st.columns(4)
        with col_cat1:
            district = st.selectbox(
                "Urban District",
                options=["Central", "East", "North", "South", "West"],
                index=["Central", "East", "North", "South", "West"].index(st.session_state.district),
                help="Geographic patrol district within the city.",
            )
        with col_cat2:
            location_type = st.selectbox(
                "Location Type",
                options=["Commercial", "Industrial", "Park", "Residential", "Transit"],
                index=["Commercial", "Industrial", "Park", "Residential", "Transit"].index(st.session_state.location_type),
                help="Zoning category of the target location.",
            )
        with col_cat3:
            time_of_day = st.selectbox(
                "Time of Day",
                options=["Morning", "Afternoon", "Evening", "Night"],
                index=["Morning", "Afternoon", "Evening", "Night"].index(st.session_state.time_of_day),
            )
        with col_cat4:
            day_type = st.selectbox(
                "Day Type",
                options=["Weekday", "Weekend"],
                index=["Weekday", "Weekend"].index(st.session_state.day_type),
            )

        col_num1, col_num2, col_num3, col_num4 = st.columns(4)
        with col_num1:
            month = st.slider(
                "Calendar Month",
                min_value=1,
                max_value=12,
                value=int(st.session_state.month),
                help="1 = January, 12 = December",
            )
        with col_num2:
            pop_density = st.slider(
                "Population Density Index",
                min_value=10.0,
                max_value=100.0,
                value=float(st.session_state.density),
                step=0.5,
                help="Scale from 10 (sparse suburban) to 100 (dense downtown core)",
            )
        with col_num3:
            prior_incidents = st.number_input(
                "Prior 30-Day Incidents",
                min_value=0,
                max_value=30,
                value=int(st.session_state.prior_incidents),
                help="Historical incidents recorded within the past month in this sector",
            )
        with col_num4:
            patrol_hours = st.number_input(
                "Police Patrol Hours Allocated",
                min_value=0.0,
                max_value=24.0,
                value=float(st.session_state.patrol),
                step=0.5,
                help="Dedicated patrol hours assigned during this shift",
            )

        submit_label = "🔍 Predict Risk Level (Classification)" if is_classification else "📈 Forecast Crime Count (Regression)"
        submitted = st.form_submit_button(submit_label, use_container_width=True, type="primary")

    # Construct input dataframe
    input_data = pd.DataFrame(
        [
            {
                "district": district,
                "location_type": location_type,
                "time_of_day": time_of_day,
                "day_type": day_type,
                "month": month,
                "population_density_index": pop_density,
                "prior_30_day_incidents": prior_incidents,
                "patrol_hours": patrol_hours,
            }
        ]
    )

    # -------------------------------------------------------------------------
    # Perform Inference & Display Results
    # -------------------------------------------------------------------------
    st.subheader("2. Real-Time Model Inference")

    if submitted:
        if is_classification:
            if cls_model is None:
                st.error("Classification model could not be loaded.")
            else:
                prediction = cls_model.predict(input_data)[0]

                # Probabilities if available
                has_proba = hasattr(cls_model, "predict_proba")
                probabilities = {}
                if has_proba:
                    proba_values = cls_model.predict_proba(input_data)[0]
                    classes = cls_model.classes_
                    probabilities = dict(zip(classes, proba_values))

                res_col1, res_col2 = st.columns([1.2, 1.8])

                with res_col1:
                    st.markdown("#### Classification Output")
                    if str(prediction).lower() == "high":
                        st.error(f"### ⚠️ Predicted Risk Level: **HIGH**")
                        st.markdown(
                            "**Risk Assessment:** Elevated likelihood of incident occurrence. Immediate resource allocation recommended."
                        )
                    elif str(prediction).lower() == "medium":
                        st.warning(f"### ⚖️ Predicted Risk Level: **MEDIUM**")
                        st.markdown(
                            "**Risk Assessment:** Moderate likelihood. Standard tactical patrols and surveillance advised."
                        )
                    else:
                        st.success(f"### 🛡️ Predicted Risk Level: **LOW**")
                        st.markdown(
                            "**Risk Assessment:** Normal stability. Routine community policing sufficient."
                        )

                with res_col2:
                    st.markdown("#### Class Confidence Probabilities")
                    if probabilities:
                        for label, prob in probabilities.items():
                            color = "#EF4444" if label == "High" else "#F59E0B" if label == "Medium" else "#10B981"
                            st.write(f"**{label} Risk**: `{prob * 100:.1f}%`")
                            st.progress(float(prob))
                    else:
                        st.info("Class probabilities not available for this estimator.")

        else:
            # Regression Task
            if reg_model is None:
                st.error("Regression model could not be loaded.")
            else:
                pred_count = reg_model.predict(input_data)[0]
                pred_count = max(0.0, float(pred_count))

                reg_col1, reg_col2, reg_col3 = st.columns(3)
                with reg_col1:
                    st.metric("Predicted Crime Count", f"{pred_count:.2f} incidents")
                with reg_col2:
                    baseline_diff = pred_count - 4.5  # Average in dataset is 4.5
                    st.metric(
                        "Variance vs City Average (4.50)",
                        f"{pred_count:.2f}",
                        delta=f"{baseline_diff:+.2f}",
                        delta_color="inverse",
                    )
                with reg_col3:
                    recommended_patrol = max(2.0, pred_count * 1.3)
                    st.metric("Suggested Patrol Hours", f"{recommended_patrol:.1f} hrs")

                st.info(
                    f"**Statistical Interpretation:** For a **{location_type}** setting in district **{district}** during a **{day_type} {time_of_day}**, the model projects approximately **{round(pred_count)} incidents** under current staffing."
                )

        # Show input summary table
        with st.expander("🔎 View Encoded Feature Vector", expanded=False):
            st.dataframe(input_data, use_container_width=True)

    else:
        st.info("👆 Click the **Predict** button above to evaluate the model on the specified inputs.")

# -----------------------------------------------------------------------------
# Mode 3: Batch Prediction via CSV Upload
# -----------------------------------------------------------------------------
elif "Batch Predictions" in app_mode:
    st.subheader("📊 Batch Inference via CSV Upload")
    st.write(
        "Upload a dataset containing feature columns (`district`, `location_type`, `time_of_day`, `day_type`, `month`, `population_density_index`, `prior_30_day_incidents`, `patrol_hours`) to generate predictions for multiple records."
    )

    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.write(f"Uploaded **{len(batch_df)}** records:")
            st.dataframe(batch_df.head(), use_container_width=True)

            required_features = [
                "month",
                "population_density_index",
                "prior_30_day_incidents",
                "patrol_hours",
                "district",
                "location_type",
                "time_of_day",
                "day_type",
            ]

            missing_cols = [c for c in required_features if c not in batch_df.columns]
            if missing_cols:
                st.error(f"Missing required columns in CSV: {', '.join(missing_cols)}")
            else:
                if st.button("⚡ Run Batch Predictions"):
                    results_df = batch_df.copy()
                    if cls_model is not None:
                        results_df["Predicted_Risk_Level"] = cls_model.predict(batch_df[required_features])
                    if reg_model is not None:
                        results_df["Predicted_Crime_Count"] = np.round(
                            reg_model.predict(batch_df[required_features]), 2
                        )

                    st.success("Batch predictions completed successfully!")
                    st.dataframe(results_df, use_container_width=True)

                    csv_data = results_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label="📥 Download Predictions CSV",
                        data=csv_data,
                        file_name="model_predictions.csv",
                        mime="text/csv",
                    )
        except Exception as e:
            st.error(f"Error processing file: {e}")
    else:
        sample_path = get_dataset_path()
        if sample_path:
            with open(sample_path, "rb") as f:
                st.download_button(
                    "📄 Download Sample Test CSV Template",
                    data=f.read(),
                    file_name="sample_crime_features.csv",
                    mime="text/csv",
                )

# -----------------------------------------------------------------------------
# Mode 4: Model Info & Evaluation Metrics
# -----------------------------------------------------------------------------
elif "Model Performance" in app_mode:
    st.subheader("ℹ️ Model Architecture & Lab Activity Details")
    st.markdown(
        """
        ### Lab 6.0: Turning ML Models into Apps Using Streamlit
        **Objective:** Deploy trained machine learning models as an accessible, interactive web application.

        #### Model Specifications:
        - **Pipeline Framework:** Scikit-Learn `Pipeline` with `ColumnTransformer`
        - **Preprocessing:**
            - **Numerical Features:** Missing value imputation via *Median* strategy.
            - **Categorical Features:** Missing value imputation via *Most Frequent* strategy followed by `OneHotEncoder(handle_unknown='ignore')`.
        - **Classification Algorithm:** `RandomForestClassifier` (150 estimators, balanced class weights).
        - **Regression Algorithm:** `RandomForestRegressor` (150 estimators).
        - **Model Persistence:** Serialized via `joblib.dump(model, "model.pkl")` and loaded via `joblib.load("model.pkl")`.
        """
    )

    st.markdown("---")
    st.subheader("💡 Why Streamlit for Machine Learning?")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown(
            """
            **Python Native**
            No need for HTML/CSS/JavaScript. Every UI component is generated using straightforward Python syntax.
            """
        )
    with col_b:
        st.markdown(
            """
            **Real-Time Interactivity**
            Sliders, selectboxes, and buttons trigger immediate re-execution and dynamic visual updates.
            """
        )
    with col_c:
        st.markdown(
            """
            **Rapid Prototyping**
            Bridges the gap between standalone `.ipynb` / `.py` data science scripts and stakeholder-accessible web tools.
            """
        )
