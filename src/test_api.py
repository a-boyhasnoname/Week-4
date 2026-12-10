# Test script for the FastAPI prediction endpoints

from fastapi.testclient import TestClient
from src.app import app

client = TestClient(app)


def test_home():
    response = client.get("/")
    assert response.status_code == 200
    print("GET / ->", response.json())


def test_predict():
    sample_employee = {
        "Age": 29,
        "YearsAtCompany": 2,
        "MonthlySalary": 3800.0,
        "SatisfactionScore": 2.1,
        "PerformanceRating": 3,
        "DistanceFromHome": 25,
        "EducationLevel_Encoded": 1,
        "OverTime_Encoded": 1,
        "Gender_Encoded": 1
    }
    response = client.post("/predict", json=sample_employee)
    assert response.status_code == 200
    print("POST /predict ->", response.json())


if __name__ == "__main__":
    test_home()
    test_predict()
    print("\nAll API tests passed!")
