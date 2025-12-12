import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ------------------------------------------
# 1️⃣ Load Dataset
# ------------------------------------------
DATASET_PATH = "./data/raw/obesity_data.csv"

df = pd.read_csv(DATASET_PATH)

print("Initial Shape:", df.shape)

# ------------------------------------------
# 2️⃣ Remove duplicates
# ------------------------------------------
df = df.drop_duplicates()

# ------------------------------------------
# 3️⃣ Handle missing values 
# (simple strategy: numerical → mean, categorical → mode)
# ------------------------------------------
for col in df.columns:
    if df[col].dtype in ['int64','float64']:
        df[col] = df[col].fillna(df[col].mean())
    else:
        df[col] = df[col].fillna(df[col].mode()[0])

# ------------------------------------------
# 4️⃣ Feature Engineering
# ------------------------------------------

# Example: BMI
if "Weight" in df.columns and "Height" in df.columns:
    df["BMI"] = df["Weight"] / (df["Height"] ** 2)

# ------------------------------------------
# 5️⃣ Encode categorical target (Obesity Level)
# ------------------------------------------
df.rename(columns={"NObeyesdad": "Obesity Level"}, inplace=True)
target_col = "Obesity Level"

le = LabelEncoder()
df[target_col] = le.fit_transform(df[target_col])

print("\nEncoded Target Classes:", le.classes_)

# ------------------------------------------
# 6️⃣ Scaling numerical features
# ------------------------------------------

num_cols = df.select_dtypes(include=['float64','int64']).columns
num_cols = [col for col in num_cols if col != target_col]

scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

print("\nScaled Numerical Columns:", num_cols)

# ------------------------------------------
# 7️⃣ Save Final Cleaned Dataset
# ------------------------------------------

df.to_csv("data/cleaned/cleaned_obesity_data.csv", index=False)

print("\nDataset cleaned + feature engineering + scaling completed!")
print("Saved as: cleaned_dataset.csv")
print("Final Shape:", df.shape)
