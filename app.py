import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
import streamlit as st
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder

model = tf.keras.models.load_model("churn_prediction_model.h5")

with open("standard_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
with open("onehot_encoder_geography.pkl", "rb") as f:
    onehot_encoder_geography = pickle.load(f)
with open("label_encoder_gender.pkl", "rb") as f:
    label_encoder_gender = pickle.load(f)

# streamlit app
st.title("Customer Churn Prediction")

# User input
geography = st.selectbox('Geography', onehot_encoder_geography.categories_[0])
gender = st.selectbox('Gender', label_encoder_gender.classes_)
age = st.slider('Age', 18, 92)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit Score')
estimated_salary = st.number_input('Estimated Salary')
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])

input_data = pd.DataFrame({
    "Geography": [geography],
    "CreditScore": [credit_score],
    "Gender": [label_encoder_gender.transform([gender])[0]],
    "Age": [age],
    "Tenure": [tenure],
    "Balance": [balance],
    "NumOfProducts": [num_of_products],
    "HasCrCard": [has_cr_card],
    "IsActiveMember": [is_active_member],
    "EstimatedSalary": [estimated_salary]
})

geo_enc = onehot_encoder_geography.transform(input_data[["Geography"]])
geo_df = pd.DataFrame(geo_enc, columns=onehot_encoder_geography.get_feature_names_out(["Geography"]))
input_data = pd.concat([input_data.drop("Geography", axis=1), geo_df], axis=1)

input_data_scaled = scaler.transform(input_data)

if st.button("Predict Churn"):
    prediction = model.predict(input_data_scaled)
    churn_probability = prediction[0][0]
    st.subheader("Churn Probability")
    st.write(f"{churn_probability:.2%}")
    if churn_probability > 0.5:
        st.warning("The customer is likely to churn.")
    else:
        st.success("The customer is unlikely to churn.")