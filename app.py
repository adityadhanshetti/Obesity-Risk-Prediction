import sys
import os
sys.path.append(os.path.abspath("src"))  # allow importing model classes

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt


# ----------------------------------------------------------
# LOAD TRAINED MODELS
# ----------------------------------------------------------
MODEL_DIR = "./src/models/"

nb = pickle.load(open(f"{MODEL_DIR}/naive_bayes.pkl", "rb"))
knn = pickle.load(open(f"{MODEL_DIR}/knn.pkl", "rb"))
softmax = pickle.load(open(f"{MODEL_DIR}/softmax.pkl", "rb"))
rf = pickle.load(open(f"{MODEL_DIR}/random_forest.pkl", "rb"))


# ----------------------------------------------------------
# STREAMLIT CONFIG
# ----------------------------------------------------------
st.set_page_config(page_title="Obesity Prediction", layout="wide")
st.title("🧠 Obesity Prediction — 17 Feature Model")
st.write("This app uses the **17-feature version** of your ML models.")


# ----------------------------------------------------------
# USER INPUT FORM MATCHING 17 FEATURES
# ----------------------------------------------------------
def user_input():
    Age = st.sidebar.slider("Age", 10, 100, 25)
    Height = st.sidebar.slider("Height (meters)", 1.20, 2.10, 1.70)
    Weight = st.sidebar.slider("Weight (kg)", 30, 160, 70)

    Gender = st.sidebar.selectbox("Gender", ["Female", "Male"])
    Family = st.sidebar.selectbox("Family History Overweight", ["no", "yes"])
    FAVC = st.sidebar.selectbox("High Caloric Food Consumption", ["no", "yes"])
    CAEC = st.sidebar.selectbox("Eating Between Meals", ["no", "Sometimes", "Frequently"])
    SMOKE = st.sidebar.selectbox("Smoking", ["no", "yes"])
    SCC = st.sidebar.selectbox("Caloric Monitoring", ["no", "yes"])
    CALC = st.sidebar.selectbox("Alcohol Consumption", ["no", "Sometimes", "Frequently"])
    MTRANS = st.sidebar.selectbox("Transportation", 
                                  ["Walking", "Bike", "Motorbike", "Public_Transportation"])

    FCVC = st.sidebar.slider("Vegetable Consumption (1–3)", 1.0, 3.0, 2.0)
    NCP = st.sidebar.slider("Meals per day (1–4)", 1, 4, 3)
    CH2O = st.sidebar.slider("Water Intake (Liters)", 1.0, 4.0, 2.0)
    FAF = st.sidebar.slider("Physical Activity (0–3)", 0.0, 3.0, 1.0)
    TUE = st.sidebar.slider("Tech Use Time (0–2)", 0.0, 2.0, 1.0)

    BMI = Weight / (Height * Height)

    df = pd.DataFrame({
        "Gender": [Gender],
        "Age": [Age],
        "Height": [Height],
        "Weight": [Weight],
        "family_history_with_overweight": [Family],
        "FAVC": [FAVC],
        "FCVC": [FCVC],
        "NCP": [NCP],
        "CAEC": [CAEC],
        "SMOKE": [SMOKE],
        "CH2O": [CH2O],
        "SCC": [SCC],
        "FAF": [FAF],
        "TUE": [TUE],
        "CALC": [CALC],
        "MTRANS": [MTRANS],
        "BMI": [BMI]
    })

    return df


raw_input_df = user_input()


# ----------------------------------------------------------
# APPLY SAME LABEL ENCODING AS TRAINING (VERY IMPORTANT)
# ----------------------------------------------------------
def encode_labels(df):
    encoded = df.copy()

    encoded["Gender"] = encoded["Gender"].map({"Female": 0, "Male": 1})
    encoded["family_history_with_overweight"] = encoded["family_history_with_overweight"].map({"no": 0, "yes": 1})
    encoded["FAVC"] = encoded["FAVC"].map({"no": 0, "yes": 1})
    encoded["SMOKE"] = encoded["SMOKE"].map({"no": 0, "yes": 1})
    encoded["SCC"] = encoded["SCC"].map({"no": 0, "yes": 1})

    encoded["CAEC"] = encoded["CAEC"].map({"no": 0, "Sometimes": 1, "Frequently": 2})
    encoded["CALC"] = encoded["CALC"].map({"no": 0, "Sometimes": 1, "Frequently": 2})
    encoded["MTRANS"] = encoded["MTRANS"].map({
        "Walking": 0,
        "Bike": 1,
        "Motorbike": 2,
        "Public_Transportation": 3
    })

    return encoded


encoded_df = encode_labels(raw_input_df)

# Ensure correct feature order:
X_cols = [
'Gender', 'Age', 'Height', 'Weight', 'family_history_with_overweight',
'FAVC', 'FCVC', 'NCP', 'CAEC', 'SMOKE', 'CH2O',
'SCC', 'FAF', 'TUE', 'CALC', 'MTRANS', 'BMI'
]

X = encoded_df[X_cols].to_numpy(dtype=float)

print("FINAL VECTOR SHAPE:", X.shape)
print("VECTOR:", X)


# ----------------------------------------------------------
# MAKE PREDICTIONS
# ----------------------------------------------------------
pred_nb = nb.predict(X)[0]
pred_knn = knn.predict(X)[0]
pred_soft = softmax.predict(X)[0]
pred_rf = rf.predict(X)[0]

label_map = {
    0: "Insufficient Weight",
    1: "Normal Weight",
    2: "Obesity Type I",
    3: "Obesity Type II",
    4: "Obesity Type III",
    5: "Overweight Level I",
    6: "Overweight Level II"
}


# ----------------------------------------------------------
# DISPLAY RESULTS
# ----------------------------------------------------------
st.subheader("🔮 Model Predictions")

pred_df = pd.DataFrame({
    "Model": ["Naive Bayes", "KNN", "Softmax Regression", "Random Forest"],
    "Prediction": [
        label_map[pred_nb],
        label_map[pred_knn],
        label_map[pred_soft],
        label_map[pred_rf],
    ]
})

st.dataframe(pred_df)


# ----------------------------------------------------------
# BAR CHART
# ----------------------------------------------------------
st.subheader("📊 Prediction Comparison Chart")

fig, ax = plt.subplots(figsize=(8, 2))
ax.bar(pred_df["Model"], pred_df["Prediction"].astype("category").cat.codes)
ax.set_ylabel("Predicted Class (Encoded)")
ax.set_title("Comparison Across Models")
st.pyplot(fig)


# ----------------------------------------------------------
# PERFORMANCE PLOTS
# ----------------------------------------------------------
st.subheader("📈 Model Performance Visualizations")

img_files = sorted([img for img in os.listdir("./src/outputs/") if img.endswith(".png")])

cols = st.columns(2)

# for i, img in enumerate(img_files):
#     with cols[i % 2]:
#         st.image(f"outputs/{img}", caption=img)
