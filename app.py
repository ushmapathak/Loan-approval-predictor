
import pickle
import streamlit as st
import pandas as pd

# Configure the app
st.set_page_config(
    page_title="Loan Approval Predictor",
    page_icon="🏦",
    layout="centered"
)

st.title("Loan Approval Predictor")
st.write(
    "Upload a CSV file containing loan applications "
    "to predict approval outcomes."
)

# Load the saved model and preprocessing objects
@st.cache_resource
def load_model():
    with open("my_model.pkl", "rb") as file:
        return pickle.load(file)

bundle = load_model()
model = bundle["model"]
scaler = bundle["scaler"]
feature_columns = bundle["feature_columns"]
numeric_features = bundle["numeric_features"]
raw_feature_columns = bundle["raw_feature_columns"]

# Upload data
uploaded_file = st.file_uploader(
    "Upload loan application CSV",
    type=["csv"]
)

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data")
    st.dataframe(data.head())

    missing_columns = [
        col for col in raw_feature_columns
        if col not in data.columns
    ]

    if missing_columns:
        st.error(
            f"Missing required columns: {missing_columns}"
        )
    else:
        if st.button("Predict Loan Approval"):
            try:
                # Keep the same input features used in training
                X = data[raw_feature_columns].copy()

                # Apply the same one-hot encoding
                X = pd.get_dummies(
                    X, drop_first=True, dtype=int
                )

                # Match the training feature columns
                X = X.reindex(
                    columns=feature_columns,
                    fill_value=0
                )

                # Apply the saved scaler
                X[numeric_features] = scaler.transform(
                    X[numeric_features]
                )

                # Generate predictions and probabilities
                predictions = model.predict(X)
                probabilities = model.predict_proba(X)[:, 1]

                # Display results
                results = data.copy()
                results["Predicted_Approval"] = [
                    "Approved" if p == 1
                    else "Not Approved"
                    for p in predictions
                ]
                results["Approval_Probability"] = (
                    probabilities.round(4)
                )

                st.subheader("Prediction Results")
                st.dataframe(results)

                st.download_button(
                    "Download Predictions",
                    data=results.to_csv(index=False),
                    file_name="loan_predictions.csv",
                    mime="text/csv"
                )

                st.caption(
                    "Predictions are model estimates, not guarantees "
                    "of actual lender decisions."
                )

            except Exception as e:
                st.error(f"Prediction error: {e}")
