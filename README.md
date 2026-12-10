# Week 4: AI Project Deployment & Capstone (FastAPI)

## Objective
1. Build an end-to-end Machine Learning project including data preprocessing, feature selection, model training, testing, and deployment using FastAPI.
2. Serialize the trained model and scaler using Joblib and create a prediction API.
3. Deploy a complete machine learning application with project documentation.

## Project Structure
```
Week4-AI-Project-Deployment/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── employee_attrition.csv         # Raw dataset
├── models/
│   ├── attrition_model.joblib         # Trained Random Forest model
│   └── scaler.joblib                  # Fitted MinMaxScaler
├── src/
│   ├── train_model.py                 # End-to-end preprocessing, training & saving
│   ├── app.py                         # FastAPI prediction server
│   └── test_api.py                    # API endpoint tests
├── outputs/                           # Evaluation plots
└── report/
    └── Week4_Report.docx              # Final submission report
```

## How to Run
```bash
# 1. Train and save the model
python src/train_model.py

# 2. Start the FastAPI server
uvicorn src.app:app --reload

# 3. Open interactive API docs in browser
# http://127.0.0.1:8000/docs

# 4. Run API tests
python src/test_api.py
```
