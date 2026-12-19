
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

st.set_page_config(
    page_title="FraudGuard AI",
    page_icon="🛡️",
    layout="wide"
)

st.sidebar.title("🛡️ FraudGuard AI")
st.sidebar.caption("Banking Fraud Detection System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Fraud Prediction",
        "Model Performance",
        "Explainable AI"
    ]
)


@st.cache_data
def load_report(filename):
    path = REPORT_DIR / filename

    if path.exists():
        return pd.read_csv(path)

    return None


@st.cache_resource
def load_prediction_components():
    model = joblib.load(
        MODEL_DIR / "fraudguard_final_model.pkl"
    )

    preprocessor = joblib.load(
        DATA_DIR / "fraud_preprocessor.pkl"
    )

    frequency_maps = joblib.load(
        DATA_DIR / "frequency_maps.pkl"
    )

    return model, preprocessor, frequency_maps


def prepare_transactions(uploaded_data, preprocessor, frequency_maps):

    X = uploaded_data.copy()

    X = X.drop(
        columns=["TransactionID", "isFraud"],
        errors="ignore"
    )

    required_columns = list(preprocessor.feature_names_in_)

    missing_columns = [
        column for column in required_columns
        if column not in X.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing {len(missing_columns)} required features: "
            f"{missing_columns[:15]}"
        )

    X = X[required_columns].copy()

    for column, mapping in frequency_maps.items():
        if column in X.columns:
            X[column] = (
                X[column]
                .fillna("__MISSING__")
                .map(mapping)
                .fillna(0)
            )

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    numerical_columns = []

    for name, transformer, columns in preprocessor.transformers_:
        if name == "num":
            numerical_columns = list(columns)

    for column in numerical_columns:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    return X


st.title("🛡️ FraudGuard AI")
st.caption("AI-Powered Banking Fraud Detection System")


if page == "Overview":

    st.header("Project Overview")

    st.write(
        "FraudGuard AI is a machine learning-based banking "
        "fraud detection system developed using the "
        "IEEE-CIS Fraud Detection dataset."
    )

    st.subheader("Business Impact")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Test Transactions", "118,108")
    col2.metric("Fraud Cases Detected", "3,329")
    col3.metric("Fraud Cases Missed", "804")
    col4.metric("False Alerts", "11,841")

    st.divider()

    st.subheader("Final Model Performance")

    metrics = load_report("final_model_metrics.csv")

    if metrics is not None:
        st.dataframe(
            metrics,
            use_container_width=True
        )
    else:
        st.warning("Final model metrics report not found.")

    st.subheader("Selected Model")
    st.success("Baseline XGBoost")

    st.write(
        "The baseline XGBoost model was selected based on "
        "its Precision-Recall AUC and fraud detection recall."
    )

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    col1.metric("Training Transactions", "590,540")
    col2.metric("Fraud Percentage", "3.50%")


elif page == "Fraud Prediction":

    st.header("Fraud Prediction")

    st.write(
        "Upload transaction records containing the same "
        "445 engineered features used during model training."
    )

    st.info(
        "The CSV must contain the original engineered feature "
        "columns. Only transaction amount and hour are not "
        "sufficient for this model."
    )

    try:
        model, preprocessor, frequency_maps = (
            load_prediction_components()
        )

        st.success("Baseline XGBoost model loaded successfully.")

        uploaded_file = st.file_uploader(
            "Upload transaction CSV",
            type=["csv"],
            help="Upload a CSV containing all required engineered features."
        )

        if uploaded_file is not None:

            uploaded_data = pd.read_csv(uploaded_file)

            if uploaded_data.empty:
                st.error("The uploaded CSV contains no transaction records.")

            else:
                st.subheader("Uploaded Transaction Data")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Uploaded Transactions",
                    f"{uploaded_data.shape[0]:,}"
                )

                col2.metric(
                    "Uploaded Columns",
                    uploaded_data.shape[1]
                )

                st.dataframe(
                    uploaded_data.head(),
                    use_container_width=True
                )

                if st.button(
                    "Predict Fraud Probability",
                    type="primary"
                ):

                    try:
                        with st.spinner(
                            "Processing transactions and generating predictions..."
                        ):

                            X_prepared = prepare_transactions(
                                uploaded_data,
                                preprocessor,
                                frequency_maps
                            )

                            X_processed = preprocessor.transform(
                                X_prepared
                            )

                            if (
                                X_processed.shape[1]
                                != model.n_features_in_
                            ):
                                raise ValueError(
                                    "Processed feature count does not "
                                    "match the trained model."
                                )

                            probabilities = model.predict_proba(
                                X_processed
                            )[:, 1]

                        results = pd.DataFrame({
                            "Transaction Number": np.arange(
                                1, len(probabilities) + 1
                            ),
                            "Fraud Probability": probabilities,
                            "Fraud Probability (%)": (
                                probabilities * 100
                            ).round(2)
                        })

                        if "TransactionID" in uploaded_data.columns:
                            results.insert(
                                0,
                                "TransactionID",
                                uploaded_data["TransactionID"].values
                            )

                        ranked_results = results.sort_values(
                            "Fraud Probability",
                            ascending=False
                        ).reset_index(drop=True)

                        st.success(
                            "Predictions generated successfully!"
                        )

                        st.divider()

                        st.subheader("Prediction Summary")

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Transactions Analyzed",
                            f"{len(probabilities):,}"
                        )

                        col2.metric(
                            "Average Fraud Probability",
                            f"{probabilities.mean():.2%}"
                        )

                        col3.metric(
                            "Highest Fraud Probability",
                            f"{probabilities.max():.2%}"
                        )

                        st.divider()

                        st.subheader(
                            "Fraud Probability Distribution"
                        )

                        histogram_counts, bin_edges = np.histogram(
                            probabilities,
                            bins=10,
                            range=(0, 1)
                        )

                        histogram_data = pd.DataFrame({
                            "Probability Range": [
                                f"{bin_edges[i]:.0%} - {bin_edges[i + 1]:.0%}"
                                for i in range(len(histogram_counts))
                            ],
                            "Number of Transactions": histogram_counts
                        })

                        st.bar_chart(
                            histogram_data.set_index(
                                "Probability Range"
                            )
                        )

                        st.caption(
                            "This chart shows how model probability "
                            "scores are distributed across transactions."
                        )

                        st.divider()

                        st.subheader(
                            "Highest Probability Transactions"
                        )

                        st.write(
                            "Transactions ranked from highest to lowest "
                            "model-estimated fraud probability."
                        )

                        st.dataframe(
                            ranked_results.head(10),
                            use_container_width=True,
                            hide_index=True
                        )

                        st.divider()

                        st.subheader("Complete Prediction Results")

                        st.dataframe(
                            results,
                            use_container_width=True,
                            hide_index=True
                        )

                        csv_data = results.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            "Download Prediction Results",
                            data=csv_data,
                            file_name="fraudguard_predictions.csv",
                            mime="text/csv"
                        )

                        st.info(
                            "Important: These values are model-estimated "
                            "probability scores, not confirmed fraud "
                            "decisions. The displayed ranking is not a "
                            "validated fraud classification threshold."
                        )

                    except Exception as error:
                        st.error(
                            f"Prediction failed: {error}"
                        )

    except Exception as error:
        st.error(
            f"Could not load prediction components: {error}"
        )


elif page == "Model Performance":

    st.header("Model Performance")

    comparison = load_report(
        "all_models_comparison.csv"
    )

    if comparison is not None:

        st.subheader("Model Comparison")

        st.dataframe(
            comparison,
            use_container_width=True
        )

        numeric_columns = comparison.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric_columns:

            selected_metric = st.selectbox(
                "Select Performance Metric",
                numeric_columns
            )

            st.bar_chart(
                comparison.set_index(
                    comparison.columns[0]
                )[selected_metric]
            )

    else:
        st.warning(
            "Model comparison report not found."
        )

    st.subheader("Final Model Metrics")

    final_metrics = load_report(
        "final_model_metrics.csv"
    )

    if final_metrics is not None:
        st.dataframe(
            final_metrics,
            use_container_width=True
        )


elif page == "Explainable AI":

    st.header("Explainable AI - SHAP")

    shap_report = load_report(
        "shap_feature_importance.csv"
    )

    if shap_report is not None:

        st.subheader("SHAP Feature Importance")

        st.dataframe(
            shap_report,
            use_container_width=True
        )

        numeric_columns = shap_report.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric_columns:

            importance_column = st.selectbox(
                "Select Importance Column",
                numeric_columns
            )

            feature_column = shap_report.columns[0]

            importance_data = (
                shap_report
                .set_index(feature_column)[importance_column]
                .head(20)
            )

            st.bar_chart(importance_data)

    else:
        st.warning(
            "SHAP feature importance report not found."
        )

    st.subheader(
        "Fraud vs Legitimate Feature Importance"
    )

    shap_comparison = load_report(
        "shap_fraud_vs_legitimate.csv"
    )

    if shap_comparison is not None:
        st.dataframe(
            shap_comparison,
            use_container_width=True
        )
    else:
        st.warning(
            "SHAP comparison report not found."
        )


st.sidebar.divider()
st.sidebar.caption("FraudGuard AI")
st.sidebar.caption("Developed by Darshan Chougule")
