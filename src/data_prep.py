import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import os

# Paths
RAW_PATH = "data/raw/obesity_data.csv"
CLEAN_PATH = "data/cleaned/cleaned_obesity_data.csv"

def load_raw(path=RAW_PATH):
    print("📌 Loading dataset from:", path)
    df = pd.read_csv(path)
    print("Initial Shape:", df.shape)
    return df

def clean_dataset(df):
    print("\n🔧 Cleaning dataset...")

    # ------------------------------------------
    # 1️⃣ Remove duplicates
    # ------------------------------------------
    df = df.drop_duplicates()

    # ------------------------------------------
    # 2️⃣ Handle missing values
    # ------------------------------------------
    for col in df.columns:
        if df[col].dtype in ["int64", "float64"]:
            df.loc[:, col] = df[col].fillna(df[col].mean())
        else:
            df.loc[:, col] = df[col].fillna(df[col].mode()[0])

    # ------------------------------------------
    # 3️⃣ Rename Target Column
    # ------------------------------------------
    if "NObeyesdad" in df.columns:
        df.rename(columns={"NObeyesdad": "Obesity Level"}, inplace=True)

    target_col = "Obesity Level"

    # ------------------------------------------
    # 4️⃣ Feature Engineering — BMI
    # ------------------------------------------
    if "Weight" in df.columns and "Height" in df.columns:
        df["BMI"] = df["Weight"] / (df["Height"] ** 2 + 1e-9)

    # ------------------------------------------
    # 5️⃣ Encode Target
    # ------------------------------------------
    le = LabelEncoder()
    df[target_col] = le.fit_transform(df[target_col])
    print("\nEncoded Target Classes:", le.classes_)

    # ------------------------------------------
    # 6️⃣ One-hot Encode categorical features
    # ------------------------------------------
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    categorical_cols = [c for c in categorical_cols if c != target_col]

    if categorical_cols:
        print("\nOne-hot encoding:", categorical_cols)
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    # ------------------------------------------
    # 7️⃣ Scale ALL numeric features except target
    # ------------------------------------------

    # ✔ Accept ALL numeric types: int64, float64, uint8, int32, float32, etc.
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    num_cols.remove(target_col)  # do NOT scale the target

    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    print("\nScaled Numerical Columns:", num_cols)

    # # ------------------------------------------
    # # 8️⃣ Final check
    # # ------------------------------------------
    # non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
    # if non_numeric:
    #     raise ValueError(f"❌ Non-numeric columns found after preprocessing: {non_numeric}")

    return df


def save_cleaned(df, path=CLEAN_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print("\n✅ Dataset cleaned + feature engineering + encoding + scaling completed!")
    print("Saved as:", path)
    print("Final Shape:", df.shape)


if __name__ == "__main__":
    df = load_raw()
    cleaned = clean_dataset(df)
    save_cleaned(cleaned)
