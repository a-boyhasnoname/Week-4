# End-to-End Training Script: Preprocessing, Feature Selection, Training, and Serialization

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
raw_path = os.path.join(base_dir, "data", "employee_attrition.csv")
models_dir = os.path.join(base_dir, "models")
outputs_dir = os.path.join(base_dir, "outputs")
os.makedirs(models_dir, exist_ok=True)
os.makedirs(outputs_dir, exist_ok=True)

print("--- End-to-End Model Training Pipeline ---\n")

# 1. Load raw data
df = pd.read_csv(raw_path)
print(f"Loaded raw dataset: {df.shape}")

# 2. Clean data
df = df.drop_duplicates().reset_index(drop=True)
df["Gender"] = df["Gender"].replace({"male": "Male", "female": "Female", "M": "Male", "F": "Female"})
df["Department"] = df["Department"].str.strip().str.title()
df["OverTime"] = df["OverTime"].replace({"yes": "Yes", "no": "No", "YES": "Yes", "NO": "No"})

numeric_cols = ["Age", "YearsAtCompany", "MonthlySalary", "SatisfactionScore", "DistanceFromHome"]
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

for col in ["Department", "EducationLevel"]:
    df[col] = df[col].fillna(df[col].mode()[0])

# Cap outliers in MonthlySalary using IQR
Q1 = df["MonthlySalary"].quantile(0.25)
Q3 = df["MonthlySalary"].quantile(0.75)
IQR = Q3 - Q1
df["MonthlySalary"] = df["MonthlySalary"].clip(lower=Q1 - 1.5 * IQR, upper=Q3 + 1.5 * IQR)

# 3. Feature Engineering & Feature Selection
# Drop EmployeeID because it is just an identifier with no predictive value
df["EducationLevel_Encoded"] = df["EducationLevel"].map({"High School": 0, "Bachelor": 1, "Master": 2, "PhD": 3})
df["OverTime_Encoded"] = df["OverTime"].map({"No": 0, "Yes": 1})
df["Gender_Encoded"] = df["Gender"].map({"Female": 0, "Male": 1})
df["Attrition_Encoded"] = df["Attrition"].map({"No": 0, "Yes": 1})

selected_features = [
    "Age", "YearsAtCompany", "MonthlySalary", "SatisfactionScore",
    "PerformanceRating", "DistanceFromHome", "EducationLevel_Encoded",
    "OverTime_Encoded", "Gender_Encoded"
]

X = df[selected_features].copy()
y = df["Attrition_Encoded"]

# 4. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Scale numeric features
scaler = MinMaxScaler()
X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
X_test[numeric_cols] = scaler.transform(X_test[numeric_cols])

# 6. Train Random Forest Classifier (with balanced class weights)
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    class_weight="balanced",
    random_state=42
)
model.fit(X_train, y_train)

# 7. Evaluate
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print(f"Test Accuracy:  {acc:.4f}")
print(f"Test Precision: {prec:.4f}")
print(f"Test Recall:    {rec:.4f}")
print(f"Test F1-Score:  {f1:.4f}")

# Save feature importance plot
importances = pd.Series(model.feature_importances_, index=selected_features).sort_values()
plt.figure(figsize=(8, 5))
importances.plot(kind="barh", color="steelblue")
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(os.path.join(outputs_dir, "01_feature_importance.png"), dpi=150)
plt.close()
print("Saved: outputs/01_feature_importance.png")

# 8. Serialize model and scaler using Joblib
model_path = os.path.join(models_dir, "attrition_model.joblib")
scaler_path = os.path.join(models_dir, "scaler.joblib")
joblib.dump(model, model_path)
joblib.dump(scaler, scaler_path)
print(f"Saved model to:  {model_path}")
print(f"Saved scaler to: {scaler_path}")
