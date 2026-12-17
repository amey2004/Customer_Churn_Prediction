
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# Load trained model
model = joblib.load("customer_churn_model.pkl")

# Get preprocessing information
preprocessor = model.named_steps["preprocessor"]

num_pipeline = preprocessor.named_transformers_["num"]
cat_pipeline = preprocessor.named_transformers_["cat"]

num_cols = list(preprocessor.transformers_[0][2])
cat_cols = list(preprocessor.transformers_[1][2])

num_medians = num_pipeline.named_steps["imputer"].statistics_
cat_categories = cat_pipeline.named_steps["encoder"].categories_

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
h1 {
    color: #17365D;
}
.metric-card {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}
.result-card {
    padding: 25px;
    border-radius: 12px;
    background-color: #ffffff;
    border: 1px solid #dbe3ef;
}
</style>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.title("📊 Churn Analytics")
st.sidebar.write("Machine Learning Dashboard")
st.sidebar.divider()
st.sidebar.info(
    "This application predicts whether a customer "
    "is likely to leave the company's services."
)
st.sidebar.caption("Model: Logistic Regression")

# Header
st.title("Customer Churn Prediction")
st.write("Understand customer behavior and predict potential churn.")
st.divider()

# Dashboard information
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("ML Algorithm", "Logistic Regression")

with col2:
    st.metric("Model Recall", "78.61%")

with col3:
    st.metric("Model F1 Score", "61.70%")

st.divider()

# Customer input section
st.subheader("👤 Customer Information")
st.write("Enter the customer details below to generate a prediction.")

customer_data = {}

with st.form("customer_form"):

    st.markdown("### Customer Details")

    categorical_col1, categorical_col2 = st.columns(2)

    for i, column in enumerate(cat_cols):
        with (categorical_col1 if i % 2 == 0 else categorical_col2):
            options = list(cat_categories[i])

            customer_data[column] = st.selectbox(
                column,
                options=options
            )

    st.markdown("### Numerical Details")

    numerical_col1, numerical_col2 = st.columns(2)

    for i, column in enumerate(num_cols):

        with (numerical_col1 if i % 2 == 0 else numerical_col2):

            default_value = float(num_medians[i])

            if column == "SeniorCitizen":
                customer_data[column] = st.selectbox(
                    column,
                    options=[0, 1]
                )
            else:
                customer_data[column] = st.number_input(
                    column,
                    min_value=0.0,
                    value=max(0.0, default_value),
                    step=1.0
                )

    submitted = st.form_submit_button(
        "🔍 Predict Customer Churn",
        use_container_width=True
    )

# Prediction section
if submitted:

    input_data = pd.DataFrame([customer_data])
    input_data = input_data.reindex(
        columns=model.feature_names_in_
    )

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.divider()
    st.subheader("📈 Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:
        if prediction == 1:
            st.error("⚠️ Customer is Likely to Churn")
        else:
            st.success("✅ Customer is Not Likely to Churn")

    with result_col2:
        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

    st.progress(float(probability))

    st.caption(
        "This percentage is the model's estimated churn probability."
    )

    st.markdown("### 💡 Business Recommendation")

    if prediction == 1:
        st.warning("""
        This customer may be at risk of leaving.

        Recommended actions:
        - Offer a personalized discount.
        - Contact the customer for feedback.
        - Provide better service support.
        - Consider a suitable long-term contract.
        """)
    else:
        st.success("""
        This customer is currently predicted as unlikely to churn.

        Recommended actions:
        - Maintain good customer service.
        - Provide loyalty benefits.
        - Continue monitoring customer satisfaction.
        """)

# Footer
st.divider()

st.caption(
    "Customer Churn Prediction | Built with Python, "
    "Pandas, Scikit-learn and Streamlit"
)
