
import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="Heart Health Analyzer",
    page_icon="&hearts;",
    layout="wide"
)


with open("heart_model.pkl", "rb") as file:
    model = pickle.load(file)


st.title("&hearts;  Heart Health Analyzer")
st.markdown("### Machine Learning Based Prediction System")
st.divider()


st.subheader("Patient Health Parameters")

with st.form("heart_prediction_form"):
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Personal Information")
        age = st.number_input(
            "Age (years)",
            min_value=1,
            max_value=120,
            value=40
        )

        sex = st.selectbox(
            "Sex (1 = Male, 0 = Female)",
            [1, 0]
        )
        st.markdown("#### Heart-related Parameters")
        cp = st.selectbox(
            "Chest Pain Type (Category 0–3)",
            [0, 1, 2, 3]
        )
        trestbps = st.number_input(
            "Resting Blood Pressure (mmHg)",
            min_value=1,
            value=120
        )

    with col2:
        st.markdown("#### Blood Test Parameters")
        chol = st.number_input(
            "Serum Cholesterol (mg/dL)",
            min_value=1,
            value=200
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar > 120 mg/dL",
            [0, 1],
            format_func=lambda x: "Yes (1)" if x == 1 else "No (0)"
        )
        st.markdown("#### Additional Parameters")

        restecg = st.selectbox(
            "Resting ECG Result (Category 0–2)",
            [0, 1, 2]
        )
        thalach = st.number_input(
            "Maximum Heart Rate Achieved (bpm)",
            min_value=1,
            value=150
        )

    st.divider()
    submitted = st.form_submit_button(
        " Predict",
    )


if submitted:
    user_data = pd.DataFrame({
        "age": [age],
        "sex": [sex],
        "cp": [cp],
        "trestbps": [trestbps],
        "chol": [chol],
        "fbs": [fbs],
        "restecg": [restecg],
        "thalach": [thalach]
    })

    prediction = model.predict(user_data)
    st.subheader("Prediction Result")
    if prediction[0] == 1:
        st.warning(
            "The model predicts a high risk of heart disease."
            "(Target = 1)."
        )
    else:
        st.success(
            "The model predicts a low risk of heart disease."
            "(Target = 0)."
        )


st.divider()

st.markdown(
    """
    <div style="text-align: center;">
        <p>Heart Health Analyzer | Built using Python,
        Pandas, Scikit-learn and Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True
)





