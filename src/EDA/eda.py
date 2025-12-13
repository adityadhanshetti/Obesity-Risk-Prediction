# 1️⃣ Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder


sns.set(style="whitegrid")

DATASET_PATH = "../../data/raw/obesity_data.csv"

# 2️⃣ Load Data
df = pd.read_csv(DATASET_PATH)

# =====================================================
# 1️⃣ BASIC DATASET CHECKS
# =====================================================
print("\n===== SHAPE OF DATASET =====")
print(df.shape)

print("\n===== COLUMN NAMES =====")
print(df.columns)

print("\n===== DATA TYPES =====")
print(df.dtypes)

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== DUPLICATES =====")
print(df.duplicated().sum())

# =====================================================
# 2️⃣ TARGET VARIABLE ANALYSIS
# =====================================================
# Re-naming the target column 'NObeyesdad' to 'Obesity Level' for clear understanding
df.rename(columns={"NObeyesdad": "Obesity Level"}, inplace=True)
target_col = "Obesity Level"


print("\n===== NUMBER OF CLASSES =====")
print(df[target_col].nunique())

print("\n===== CLASS LABELS =====")
print(df[target_col].unique())

print("\n===== CLASS DISTRIBUTION =====")
print(df[target_col].value_counts())

print("\n===== CLASS DISTRIBUTION (%) =====")
print(df[target_col].value_counts(normalize=True) * 100)

# 📊 Class distribution plot
plt.figure(figsize=(7,5))
sns.countplot(data=df, x=target_col, palette="viridis")
plt.title("Class Distribution")
plt.savefig("../EDA/plots/class-distribution.png", dpi=300, bbox_inches="tight")
plt.show()

# =====================================================
# 3️⃣ NUMERICAL FEATURE ANALYSIS
# =====================================================

num_cols = df.select_dtypes(include=np.number).columns.tolist()

print("\n===== NUMERICAL COLUMNS =====")
print(num_cols)

print("\n===== SUMMARY STATISTICS =====")
print(df[num_cols].describe())

# 📊 Pairplot (shows relationship between features & target)
# sns.pairplot(df[num_cols + [target_col]], hue=target_col, diag_kind="kde")
# plt.show()

# 📊 Boxplot for outlier detection
# plt.figure(figsize=(15,6))
# df[num_cols].boxplot()
# plt.title("Numerical Features Outlier Detection")
# plt.xticks(rotation=90)
# plt.savefig("../EDA/plots/Numerical-Features-Outlier-Detection", dpi=500, bbox_inches="tight")
# plt.show()

    
# 📊 Distribution plots
# for col in num_cols:
#     plt.figure(figsize=(6,4))
#     sns.histplot(df[col], kde=True, bins=30)
#     plt.title(f"Distribution of {col}")
#     plt.savefig(f"../EDA/plots/distribution-plots/{col}-distribution", dpi=500, bbox_inches="tight")
#     plt.show()

# =====================================================
# 4️⃣ CATEGORICAL FEATURE ANALYSIS
# =====================================================

cat_cols = df.select_dtypes(include=['object']).columns.tolist()

if target_col in cat_cols:
    cat_cols.remove(target_col)

print("\n===== CATEGORICAL COLUMNS =====")
print(cat_cols)

# for col in cat_cols:
#     print(f"\n===== {col} VALUE COUNTS =====")
#     print(df[col].value_counts())

#     # 📊 Countplot
#     plt.figure(figsize=(7,4))
#     sns.countplot(data=df, x=col, palette="magma")
#     plt.title(f"Distribution of {col}")
#     plt.xticks(rotation=45)
#     plt.show()

# =====================================================
# 5️⃣ CORRELATION ANALYSIS
# =====================================================

plt.figure(figsize=(12,10))
corr_before_bmi = df[num_cols].corr()
sns.heatmap(corr_before_bmi, annot=True, fmt=".2f", cmap="coolwarm", square=False, cbar_kws={"shrink": .8})
plt.title("Correlation Heatmap (Before BMI Feature Engineering)")
plt.tight_layout()
plt.savefig("../EDA/plots/Correlation-Heatmap-before-BMI.png", dpi=300, bbox_inches="tight")
plt.show()

# =====================================================
# 6️⃣ OUTLIER ANALYSIS USING IQR
# =====================================================
print("\n===== OUTLIER ANALYSIS (IQR) =====")

for col in num_cols:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    outliers = df[(df[col] < Q1 - 1.5 * IQR) | (df[col] > Q3 + 1.5 * IQR)]
    print(f"{col}: {len(outliers)} outliers")

# =====================================================
# 7️⃣ MISSING VALUE VISUALIZATION
# =====================================================

# plt.figure(figsize=(10,6))
# sns.heatmap(df.isnull(), cbar=False)
# plt.title("Missing Values Heatmap")
# plt.show()

# =====================================================
# 8️⃣ FEATURE VS TARGET (IMPORTANT FOR MULTICLASS)
# =====================================================

# # 📊 Numerical vs Target box plots
# for col in num_cols:
#     plt.figure(figsize=(7,4))
#     sns.boxplot(data=df, x=target_col, y=col, palette="Set2")
#     plt.title(f"{col} vs {target_col}")
#     plt.savefig(f"../EDA/plots/Numerical-vs-Target-box-plots/{col}-VS-obesity-level", dpi=300, bbox_inches="tight")
#     plt.show()

# # 📊 Categorical vs Target
# for col in cat_cols:
#     plt.figure(figsize=(7,4))
#     sns.countplot(data=df, x=col, hue=target_col)
#     plt.title(f"{col} vs {target_col}")
#     plt.xticks(rotation=45)
#     plt.savefig(f"../EDA/plots/Categorical-vs-Target-count-plots/{col}-VS-obesity-level", dpi=300, bbox_inches="tight")   
#     plt.show()

# ====== Bar plots (mean of numerical features per target) ======
# for col in num_cols:
#     plt.figure(figsize=(8,5))
#     means = df.groupby(target_col)[col].mean().reset_index()
#     sns.barplot(data=means, x=target_col, y=col, palette="magma")
#     plt.title(f"Average {col} per {target_col}")
#     plt.xlabel(target_col)
#     plt.ylabel(f"Average {col}")
#     plt.xticks(rotation=45)
#     plt.savefig(f"../EDA/plots/Numerical-vs-Target-bar-plots/{col}-mean-by-obesity-level.png", dpi=300, bbox_inches="tight")
#     plt.show()

# =====================================================
# 9️⃣ CHECK MULTICOLLINEARITY (VIF)
# =====================================================

# from statsmodels.stats.outliers_influence import variance_inflation_factor

# print("\n===== VIF VALUES =====")
# vif_data = pd.DataFrame()
# vif_data["Feature"] = num_cols
# vif_data["VIF"] = [variance_inflation_factor(df[num_cols].values, i) for i in range(len(num_cols))]
# print(vif_data)

# =====================================================
# 🔟 FINAL CLEAN SUMMARY
# =====================================================
print("\n===== FINAL SUMMARY =====")
print("Numerical columns:", num_cols)
print("Categorical columns:", cat_cols)
print("Target column:", target_col)
print("Missing values:", df.isnull().sum().sum())
print("Duplicates:", df.duplicated().sum())



df_fe = df.copy()

# ------------------------------------------
# 1️⃣ FEATURE: BMI
# ------------------------------------------
if "Weight" in df.columns and "Height" in df.columns:
    df_fe["BMI"] = df["Weight"] / (df["Height"]**2)

    # 🔹 Distribution Plot
    plt.figure(figsize=(6,4))
    sns.histplot(df_fe["BMI"], kde=True, bins=30)
    plt.title("BMI Distribution")
    plt.savefig(f"../EDA/plots/distribution-plots/BMI-distribution", dpi=500, bbox_inches="tight")
    
    plt.show()

    # 🔹 Boxplot
    plt.figure(figsize=(6,4))
    sns.boxplot(x=df_fe["BMI"])
    plt.title("BMI Outlier Check")
    plt.show()
    
    plt.figure(figsize=(10,6))
    sns.boxplot(data=df_fe, x="Obesity Level", y="BMI", palette="Set3")
    plt.title("BMI vs Obesity Level")
    plt.xlabel("Obesity Level")
    plt.ylabel("BMI")
    plt.xticks(rotation=45)
    plt.savefig("../EDA/plots/Numerical-vs-Target-box-plots/BMI-vs-obesity-level.png", dpi=300, bbox_inches="tight")
    plt.show()


# ------------------------------------------
# 5️⃣ CORRELATION HEATMAP (After FE)
# ------------------------------------------

plt.figure(figsize=(12,8))
num_cols_fe = df_fe.select_dtypes(include=['float64','int64']).columns
sns.heatmap(df_fe[num_cols_fe].corr(),annot=True, cmap="coolwarm")
plt.title("Correlation After Feature Engineering")
plt.savefig("../EDA/plots/Correlation-Heatmap-after-BMI.png", dpi=300, bbox_inches="tight")
plt.show()



print("Feature Engineering + Plots Completed!")



# =====================================================
# 🔥 Correlation Between Target & All Other Columns
# =====================================================


df_temp = df_fe.copy()
le = LabelEncoder()
df_temp[target_col] = le.fit_transform(df_temp[target_col])

num_df = df_temp.select_dtypes(include=['float64','int64'])
target_corr = num_df.corr()[target_col].sort_values(ascending=False)

print("\n===== Correlation (Categorical Target Encoded) =====")
print(target_corr)



plt.figure(figsize=(10,8))
target_corr.drop(target_col).sort_values().plot(kind='barh', color='teal')
plt.title("Correlation of Features with Target")
plt.xlabel("Correlation")
plt.ylabel("Features")
plt.show()


