import os
from datetime import datetime

import pandas as pd
import plotly.express as px
import streamlit as st

from api_client import call_health, call_model_info, call_predict, call_predict_batch


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(page_title="Fraud Detection Dashboard", page_icon="💳", layout="wide")


# =========================================================
# SESSION STATE
# =========================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def create_business_narrative(result: dict) -> str:
    probability = float(result.get("fraud_probability", 0.0))
    threshold = float(result.get("threshold_used", 0.8))
    prediction = bool(result.get("is_fraud_prediction", False))
    confidence = result.get("confidence_level", "Unknown")

    if prediction:
        return (
            f"This transaction has a fraud probability of {probability:.2%}, "
            f"which is above the model threshold of {threshold:.2%}. "
            f"It has been flagged for manual review. "
            f"The prediction confidence is {confidence}."
        )

    return (
        f"This transaction has a fraud probability of {probability:.2%}, "
        f"which is below the model threshold of {threshold:.2%}. "
        f"It is currently classified as legitimate. "
        f"The prediction confidence is {confidence}."
    )


def display_business_narrative(result: dict) -> None:
    narrative = result.get("business_narrative") or create_business_narrative(result)
    narrative_html = str(narrative).replace("\n", "<br>")

    st.subheader("Business Explanation")

    st.markdown(
        f"""
        <div style="padding:20px; background-color:#f0f2f6; border-left:6px solid #2c5282;
        border-radius:8px; font-size:17px; line-height:1.6;">
        {narrative_html}
        </div>
        """,
        unsafe_allow_html=True
    )


def display_shap_explanation(result: dict) -> None:
    shap_features = result.get("top_features", result.get("shap_top_features", []))

    if not shap_features:
        st.info("No SHAP explanation was returned for this prediction.")
        return

    shap_df = pd.DataFrame(shap_features)

    if shap_df.empty:
        st.info("No SHAP explanation was returned for this prediction.")
        return

    if "feature" not in shap_df.columns:
        st.warning("SHAP response does not contain feature names.")
        return

    shap_column = None

    if "shap_contribution" in shap_df.columns:
        shap_column = "shap_contribution"
    elif "shap_value" in shap_df.columns:
        shap_column = "shap_value"
    elif "shap" in shap_df.columns:
        shap_column = "shap"

    if shap_column is None:
        st.warning("SHAP response does not contain contribution values.")
        return

    shap_df[shap_column] = pd.to_numeric(shap_df[shap_column], errors="coerce")
    shap_df = shap_df.dropna(subset=[shap_column])

    if shap_df.empty:
        st.warning("SHAP values returned by the API are invalid.")
        return

    if "direction" not in shap_df.columns:
        shap_df["direction"] = shap_df[shap_column].apply(
            lambda value: "increases_fraud_risk" if value > 0 else "decreases_fraud_risk"
        )

    direction_labels = {
        "increases_fraud_risk": "Increases fraud risk",
        "decreases_fraud_risk": "Decreases fraud risk",
        "Increases fraud risk": "Increases fraud risk",
        "Decreases fraud risk": "Decreases fraud risk"
    }

    shap_df["impact"] = shap_df["direction"].map(direction_labels)

    shap_df["impact"] = shap_df["impact"].fillna(
        shap_df[shap_column].apply(
            lambda value: "Increases fraud risk" if value > 0 else "Decreases fraud risk"
        )
    )

    shap_df["absolute_impact"] = shap_df[shap_column].abs()
    chart_df = shap_df.sort_values("absolute_impact", ascending=True)

    st.subheader("SHAP Transaction Explanation")

    figure = px.bar(
        chart_df,
        x=shap_column,
        y="feature",
        color="impact",
        orientation="h",
        title="Top Features Influencing This Prediction",
        labels={shap_column: "SHAP Contribution", "feature": "Feature", "impact": "Direction"},
        color_discrete_map={"Increases fraud risk": "red", "Decreases fraud risk": "green"}
    )

    figure.add_vline(x=0, line_dash="dash")
    st.plotly_chart(figure, use_container_width=True)

    display_columns = [
        column
        for column in ["feature", "value", "feature_value", shap_column, "direction"]
        if column in shap_df.columns
    ]

    table_df = shap_df.sort_values(shap_column, key=lambda series: series.abs(), ascending=False)

    st.dataframe(table_df[display_columns], use_container_width=True, hide_index=True)


def add_prediction_to_history(transaction: dict, result: dict) -> None:
    history_record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "transaction_id": result.get(
            "transaction_id",
            result.get("TransactionID", transaction.get("TransactionID"))
        ),
        "transaction_amount": transaction.get("TransactionAmt"),
        "fraud_probability": result.get("fraud_probability"),
        "is_fraud_prediction": result.get("is_fraud_prediction"),
        "confidence_level": result.get("confidence_level"),
        "threshold_used": result.get("threshold_used"),
        "model_version": result.get("model_version")
    }

    st.session_state.history.append(history_record)


# =========================================================
# SIDEBAR
# =========================================================

default_api_url = os.getenv("FASTAPI_URL", "http://127.0.0.1:8000")

with st.sidebar:
    st.header("API Settings")

    api_url = st.text_input(
        "FastAPI URL",
        value=default_api_url,
        help="Local URL is used during development. FASTAPI_URL is used during deployment."
    ).rstrip("/")

    st.metric("Predictions in History", len(st.session_state.history))

    if st.button("Check API Status", use_container_width=True):
        try:
            health_result = call_health(api_url)
            st.success("FastAPI is running.")
            st.json(health_result)

        except RuntimeError as exc:
            st.error(str(exc))

        except Exception as exc:
            st.error(f"Unable to check API status: {exc}")

    st.divider()
    st.write("Local FastAPI command:")
    st.code("uvicorn src.api.main:app --reload", language="bash")


# =========================================================
# MAIN PAGE
# =========================================================

st.title("💳 Fraud Detection Dashboard")

st.write(
    """
    Score individual transactions, process batch CSV files, review SHAP explanations,
    inspect model information and download prediction history.
    """
)

single_tab, batch_tab, model_tab, history_tab = st.tabs(
    ["Single Prediction", "Batch Scoring", "Model Info", "History"]
)


# =========================================================
# SINGLE PREDICTION
# =========================================================

with single_tab:
    with st.form("single_prediction_form"):
        st.subheader("Transaction Details")

        col1, col2 = st.columns(2)

        with col1:
            transaction_id = st.number_input("Transaction ID", min_value=1, value=100001, step=1)
            transaction_amount = st.number_input("Transaction Amount", min_value=0.01, value=125.50, step=1.0)
            product_cd = st.selectbox("Product Code", options=["W", "H", "C", "S", "R"])

        with col2:
            card1 = st.number_input("Card 1", min_value=0, value=12695, step=1)
            card4 = st.selectbox("Card Network", options=["visa", "mastercard", "american express", "discover"])
            email_domain = st.text_input("Purchaser Email Domain", value="gmail.com")

        submitted = st.form_submit_button("Predict Fraud Risk", type="primary", use_container_width=True)

    if submitted:
        transaction = {
            "TransactionID": int(transaction_id),
            "TransactionAmt": float(transaction_amount),
            "ProductCD": product_cd,
            "card1": int(card1),
            "card4": card4,
            "P_emaildomain": email_domain
        }

        try:
            with st.spinner("Scoring transaction and generating SHAP explanation..."):
                result = call_predict(transaction=transaction, api_url=api_url, explain=True)

            st.session_state.latest_result = result
            add_prediction_to_history(transaction, result)
            st.success("Prediction and explanation completed successfully.")

        except RuntimeError as exc:
            st.error(str(exc))

        except Exception as exc:
            st.error(f"Unexpected dashboard error: {exc}")

    result = st.session_state.latest_result

    if result:
        probability = float(result.get("fraud_probability", 0.0))
        prediction = bool(result.get("is_fraud_prediction", False))
        confidence = result.get("confidence_level", "Unknown")
        threshold = float(result.get("threshold_used", 0.0))
        latency = result.get("latency_ms", result.get("prediction_time_ms"))

        st.subheader("Prediction Result")

        metric1, metric2, metric3, metric4, metric5 = st.columns(5)

        metric1.metric("Fraud Probability", f"{probability:.2%}")
        metric2.metric("Prediction", "Fraud" if prediction else "Legitimate")
        metric3.metric("Confidence", str(confidence))
        metric4.metric("Threshold", f"{threshold:.2f}")
        metric5.metric("Latency", f"{float(latency):.2f} ms" if latency is not None else "N/A")

        if prediction:
            st.error("This transaction has been flagged as potentially fraudulent.")
        else:
            st.success("This transaction is currently classified as legitimate.")

        display_business_narrative(result)
        display_shap_explanation(result)

        with st.expander("View Raw API Response"):
            st.json(result)


# =========================================================
# BATCH SCORING
# =========================================================

with batch_tab:
    st.header("📂 Batch Transaction Scoring")

    st.write(
        """
        Upload a CSV file containing multiple transactions.
        The API will return a fraud score for every row.
        """
    )

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"], key="batch_csv")

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)

        except Exception as exc:
            st.error(f"Unable to read CSV: {exc}")
            st.stop()

        st.subheader("Uploaded Data Preview")
        st.dataframe(batch_df.head(), use_container_width=True)
        st.success(f"Loaded {len(batch_df)} transactions.")

        if batch_df.empty:
            st.warning("The uploaded CSV contains no rows.")

        elif "TransactionAmt" not in batch_df.columns:
            st.error("The CSV must contain a TransactionAmt column.")

        elif len(batch_df) > 1000:
            st.error("Maximum batch size is 1000 transactions.")

        else:
            run_batch = st.button("Run Batch Prediction", type="primary", use_container_width=True)

            if run_batch:
                try:
                    clean_df = batch_df.astype(object).where(pd.notna(batch_df), None)
                    transactions = clean_df.to_dict(orient="records")

                    with st.spinner(f"Scoring {len(transactions)} transactions..."):
                        batch_result = call_predict_batch(transactions=transactions, api_url=api_url)

                    predictions = batch_result.get("predictions", [])

                    if not predictions:
                        st.warning("The API returned no predictions.")

                    else:
                        results_df = pd.DataFrame(predictions)
                        required_columns = {"fraud_probability", "is_fraud_prediction"}
                        missing_columns = required_columns.difference(results_df.columns)

                        if missing_columns:
                            st.error(f"Batch response is missing columns: {', '.join(sorted(missing_columns))}")

                        else:
                            st.success(f"Successfully scored {len(results_df)} transactions.")

                            total_transactions = len(results_df)
                            fraud_count = int(results_df["is_fraud_prediction"].fillna(False).sum())
                            average_probability = float(results_df["fraud_probability"].mean())
                            maximum_probability = float(results_df["fraud_probability"].max())

                            metric1, metric2, metric3, metric4 = st.columns(4)

                            metric1.metric("Total Transactions", total_transactions)
                            metric2.metric("Fraud Predictions", fraud_count)
                            metric3.metric("Average Fraud Probability", f"{average_probability:.2%}")
                            metric4.metric("Maximum Fraud Probability", f"{maximum_probability:.2%}")

                            st.subheader("Prediction Results")
                            st.dataframe(results_df, use_container_width=True)

                            chart_df = results_df.copy()

                            if "transaction_id" not in chart_df.columns:
                                chart_df["transaction_id"] = range(1, len(chart_df) + 1)

                            color_column = "is_fraud_prediction" if "is_fraud_prediction" in chart_df.columns else None

                            figure = px.bar(
                                chart_df,
                                x="transaction_id",
                                y="fraud_probability",
                                color=color_column,
                                title="Fraud Probability by Transaction",
                                labels={
                                    "transaction_id": "Transaction ID",
                                    "fraud_probability": "Fraud Probability",
                                    "is_fraud_prediction": "Fraud Prediction"
                                }
                            )

                            threshold_value = (
                                float(results_df["threshold_used"].iloc[0])
                                if "threshold_used" in results_df.columns
                                else 0.8
                            )

                            figure.add_hline(y=threshold_value, line_dash="dash", annotation_text="Fraud threshold")
                            figure.update_layout(yaxis_tickformat=".0%")
                            st.plotly_chart(figure, use_container_width=True)

                            csv_data = results_df.to_csv(index=False).encode("utf-8")

                            st.download_button(
                                label="Download Prediction Results",
                                data=csv_data,
                                file_name="fraud_predictions.csv",
                                mime="text/csv",
                                use_container_width=True
                            )

                            with st.expander("View Raw Batch API Response"):
                                st.json(batch_result)

                except RuntimeError as exc:
                    st.error(str(exc))

                except Exception as exc:
                    st.error(f"Unexpected batch-scoring error: {exc}")


# =========================================================
# MODEL INFORMATION
# =========================================================

with model_tab:
    st.header("🤖 Model Information")

    st.write("This page retrieves deployed model metadata directly from the FastAPI service.")

    if st.button("Load Model Information", type="primary", use_container_width=True):
        try:
            with st.spinner("Loading model metadata..."):
                model_info = call_model_info(api_url)

            st.success("Model information loaded.")

            model_name = model_info.get("model_name", "Unknown")
            model_version = model_info.get("model_version", "Unknown")
            training_date = model_info.get("training_date", "Unknown")
            framework = model_info.get("framework", "Unknown")
            threshold = model_info.get("threshold", model_info.get("threshold_used", "Unknown"))
            n_features = model_info.get("n_features", model_info.get("feature_count", "Unknown"))
            test_metrics = model_info.get("test_metrics", {})

            st.subheader("Model Metadata")

            meta1, meta2, meta3, meta4 = st.columns(4)

            meta1.write("**Model**")
            meta1.write(str(model_name))
            meta2.metric("Version", str(model_version))
            meta3.write("**Training Date**")
            meta3.write(str(training_date))
            meta4.metric("Framework", str(framework))

            info1, info2 = st.columns(2)

            info1.metric("Number of Features", str(n_features))
            info2.metric("Classification Threshold", str(threshold))

            st.subheader("Test Performance")

            performance1, performance2, performance3 = st.columns(3)

            roc_auc = test_metrics.get("roc_auc")
            pr_auc = test_metrics.get("pr_auc")
            f1_score = test_metrics.get("f1_score")

            performance1.metric("ROC-AUC", f"{float(roc_auc):.4f}" if roc_auc is not None else "N/A")
            performance2.metric("PR-AUC", f"{float(pr_auc):.4f}" if pr_auc is not None else "N/A")
            performance3.metric("F1 Score", f"{float(f1_score):.4f}" if f1_score is not None else "N/A")

            with st.expander("View Complete Model Metadata"):
                st.json(model_info)

        except RuntimeError as exc:
            st.error(str(exc))

        except Exception as exc:
            st.error(f"Unable to load model information: {exc}")


# =========================================================
# PREDICTION HISTORY
# =========================================================

with history_tab:
    st.header("🕘 Prediction History")

    history = st.session_state.history

    if not history:
        st.info("No predictions have been made in this Streamlit session.")

    else:
        history_df = pd.DataFrame(history)

        total_predictions = len(history_df)
        fraud_predictions = int(history_df["is_fraud_prediction"].fillna(False).sum())
        average_probability = float(history_df["fraud_probability"].mean())

        history_metric1, history_metric2, history_metric3 = st.columns(3)

        history_metric1.metric("Total Predictions", total_predictions)
        history_metric2.metric("Fraud Predictions", fraud_predictions)
        history_metric3.metric("Average Fraud Probability", f"{average_probability:.2%}")

        st.dataframe(history_df, use_container_width=True, hide_index=True)

        if "fraud_probability" in history_df.columns:
            history_figure = px.line(
                history_df,
                x="timestamp",
                y="fraud_probability",
                markers=True,
                title="Fraud Probability Across Session Predictions",
                labels={"timestamp": "Prediction Time", "fraud_probability": "Fraud Probability"}
            )

            history_figure.update_layout(yaxis_tickformat=".0%")
            st.plotly_chart(history_figure, use_container_width=True)

        history_csv = history_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Prediction History",
            data=history_csv,
            file_name="prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

        if st.button("Clear History", use_container_width=True):
            st.session_state.history = []
            st.session_state.latest_result = None
            st.rerun() 