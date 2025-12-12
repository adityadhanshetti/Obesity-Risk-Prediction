# 📘 Obesity Risk Prediction — Machine Learning Project

This project implements a complete machine learning pipeline to predict **obesity levels** using demographic, lifestyle, and behavioral features. It includes **EDA**, **data preprocessing**, **feature engineering**, **model training**, and **evaluation** across multiple classification algorithms.

---

## 📂 Dataset Overview

- **Samples:** 2,111 individuals  
- **Region:** Latin America  
- **Total Features:** 17  
- **Target Variable:** `NObeyesdad` (renamed to `Obesity Level`)  
- **Classes:** 7 Obesity categories  

### **Obesity Categories**
- Insufficient Weight  
- Normal Weight  
- Overweight Level I  
- Overweight Level II  
- Obesity Type I  
- Obesity Type II  
- Obesity Type III  

The dataset captures demographic attributes, dietary habits, physical activity, and behavioral patterns.

---

## 📑 Feature Dictionary (Summary)

| Variable | Type | Description |
|----------|-------|-------------|
| Gender | Categorical | Biological gender |
| Age | Continuous | Participant age |
| Height | Continuous | Height (meters) |
| Weight | Continuous | Weight (kg) |
| FCVC | Integer | Vegetable consumption frequency |
| FAF | Continuous | Physical activity frequency |
| TUE | Integer | Daily technological device usage |
| CH2O | Continuous | Daily water intake |
| SMOKE | Binary | Smoking indicator |
| CALC | Categorical | Alcohol consumption frequency |
| MTRANS | Categorical | Transportation method |
| family_history_with_overweight | Binary | Overweight in family |
| FAVC | Binary | High-caloric food frequency |
| CAEC | Categorical | Eating between meals |
| SCC | Binary | Monitoring calorie intake |
| NCP | Continuous | Number of main meals |
| **NObeyesdad** | Target | Obesity level (7 classes) |

**All features have no missing values.**

---

## 🔍 Exploratory Data Analysis (EDA)

### Key Insights:
- Dataset is **balanced**, allowing accuracy to be a reliable metric.
- **BMI (engineered feature)** has a very strong correlation with Weight (r ≈ 0.93).
- Outliers (e.g., 173 kg at age 18) were identified but handled through scaling.
- Behavioral factors such as **water intake, physical activity, vegetable consumption** show moderate correlation with obesity.
- VIF analysis confirms **low multicollinearity**.

---

## 🛠 Preprocessing Pipeline

Steps performed:

1. Remove duplicate rows  
2. Mean/mode imputation (precautionary)  
3. Encode categorical features (binary + one-hot encoding)  
4. Add BMI feature:
   ```python
   BMI = Weight / (Height ** 2)
5. Standardize numerical fields using StandardScaler
6. Label-encode the target variable
7. Export cleaned dataset for model training

##  Models Implemented
- Gaussian Naive Bayes
- K-Nearest Neighbors (k = 5)
- Softmax Regression (Multinomial Logistic Regression)
- Random Forest (10 trees, max_depth = 8)

##  Evaluation Metrics:
- Accuracy
- Macro Precision
- Macro Recall
- Macro F1 Score
- Confusion Matrix

##  Model Performance
Test Set Results

| Model                | Accuracy   | Macro F1   |
| -------------------- | ---------- | ---------- |
| Gaussian Naive Bayes | 0.7703     | 0.7337     |
| KNN                  | 0.8971     | 0.8586     |
| Softmax Regression   | 0.8636     | 0.8435     |
| **Random Forest**    | **0.9689** | **0.9675** |


##  Best Model: Random Forest
- Achieved ~97% accuracy
- Excellent precision and recall across all classes
- Minimal misclassifications

##  Key Findings
- BMI is a highly predictive engineered feature and essential for obesity classification.
- Random Forest consistently outperforms linear and probabilistic models.
- Naive Bayes performs worst due to correlated features violating independence assumptions.
- Dataset quality is high (clean, balanced, no missing data).
