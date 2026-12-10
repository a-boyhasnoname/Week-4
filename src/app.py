# FastAPI Prediction Service for Employee Attrition

import os
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = joblib.load(os.path.join(base_dir, "models", "attrition_model.joblib"))
scaler = joblib.load(os.path.join(base_dir, "models", "scaler.joblib"))

app = FastAPI(
    title="Employee Attrition Prediction API",
    description="Predicts whether an employee is likely to leave based on HR features.",
    version="1.0.0"
)

NUMERIC_COLS = ["Age", "YearsAtCompany", "MonthlySalary", "SatisfactionScore", "DistanceFromHome"]
FEATURE_ORDER = [
    "Age", "YearsAtCompany", "MonthlySalary", "SatisfactionScore",
    "PerformanceRating", "DistanceFromHome", "EducationLevel_Encoded",
    "OverTime_Encoded", "Gender_Encoded"
]


class EmployeeInput(BaseModel):
    Age: float
    YearsAtCompany: float
    MonthlySalary: float
    SatisfactionScore: float
    PerformanceRating: int
    DistanceFromHome: float
    EducationLevel_Encoded: int  # 0=High School, 1=Bachelor, 2=Master, 3=PhD
    OverTime_Encoded: int        # 0=No, 1=Yes
    Gender_Encoded: int          # 0=Female, 1=Male


@app.get("/")
def home():
    return {"message": "Employee Attrition Prediction API is running. Visit /docs for Swagger UI."}


@app.post("/predict")
def predict_attrition(employee: EmployeeInput):
    input_df = pd.DataFrame([employee.model_dump()])[FEATURE_ORDER]
    input_df[NUMERIC_COLS] = scaler.transform(input_df[NUMERIC_COLS])

    prediction = int(model.predict(input_df)[0])
    probability = float(model.predict_proba(input_df)[0][1])

    return {
        "attrition_prediction": "Yes" if prediction == 1 else "No",
        "attrition_probability": round(probability, 4)
    }
