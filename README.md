# Employee Attrition Prediction System

An end-to-end Machine Learning project that predicts whether an employee is likely to leave an organization using HR analytics data. The project includes data preprocessing, exploratory data analysis, feature engineering, model comparison, hyperparameter tuning, explainability with SHAP, and deployment using Streamlit.

---

## Project Overview

Employee attrition is a major challenge for organizations as it affects productivity, recruitment costs, and employee morale.

This project uses Machine Learning to analyze employee information and predict the likelihood of employee attrition. The final model is deployed as an interactive Streamlit web application for real-time predictions.

---

## Problem Statement

Develop a machine learning model capable of predicting employee attrition based on demographic, job-related, and workplace satisfaction factors.

The objective is to help HR departments identify employees at risk of leaving and take proactive retention measures.

---

## Dataset

**Dataset:** IBM HR Analytics Employee Attrition Dataset

The dataset contains employee-related information such as:

- Age
- Business Travel
- Department
- Job Role
- Monthly Income
- Job Satisfaction
- Environment Satisfaction
- Work-Life Balance
- Overtime
- Total Working Years
- Years at Company
- Performance Rating
- Stock Option Level
- and several other HR-related features.

Target Variable:

- **Attrition**
  - 0 → Employee Stays
  - 1 → Employee Leaves

---

## Project Workflow

```
Data Collection
        │
        ▼
Exploratory Data Analysis
        │
        ▼
Data Cleaning
        │
        ▼
Feature Selection
        │
        ▼
Feature Engineering
        │
        ▼
Model Training
        │
        ▼
Model Evaluation
        │
        ▼
Hyperparameter Tuning
        │
        ▼
Threshold Tuning
        │
        ▼
Model Explainability (SHAP)
        │
        ▼
Streamlit Deployment
```

---

## Exploratory Data Analysis

Performed extensive EDA including:

- Missing value analysis
- Duplicate value check
- Unique value analysis
- Numerical feature distribution
- Categorical feature analysis
- Correlation heatmap
- Feature relationship analysis
- Attrition distribution

---

## Feature Engineering

The following preprocessing techniques were applied:

- One-Hot Encoding for categorical variables
- Feature correlation analysis
- Variance Inflation Factor (VIF) analysis
- Pipeline-based preprocessing using Scikit-learn ColumnTransformer

---

## Machine Learning Models

The following models were trained and compared:

- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier

The final model selected was:

**XGBoost Classifier**

because it provided the best balance between Precision, Recall, F1-Score, and ROC-AUC.

---

## Model Evaluation

Evaluation metrics used:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC Score
- Confusion Matrix
- Cross Validation

Additional optimization:

- Hyperparameter Tuning
- Threshold Tuning

---

## Model Explainability

To understand model predictions:

- Feature Importance
- SHAP Summary Plot

This improves model interpretability and helps explain why predictions are made.

---

## Deployment

The final model is deployed using **Streamlit**.

Features include:

- User-friendly interface
- Employee information form
- Real-time prediction
- Attrition probability
- Risk level estimation
- HR recommendations based on prediction

---

## Project Structure

```
Employee-Attrition-Prediction/
│
├── app.py
├── requirements.txt
├── README.md
├── models/
│   └── xgb_model.pkl
├── notebooks/
│   └── Employee_Attrition_Prediction.ipynb
├── data/
│   └── employee_attrition.csv
└── screenshots/
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/ItzSrujan/Employee_Attrition_Prediction.git
```

Move into the project directory

```bash
cd Employee_Attrition_Prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the Streamlit application

```bash
streamlit run app.py
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Streamlit
- Pickle

---

## Future Improvements

- Docker deployment
- Cloud deployment (AWS / Azure / GCP)
- Employee retention recommendation engine
- Model monitoring
- Automated retraining pipeline
- MLOps integration using MLflow

---

## Author

**Srujan Pote**

GitHub:
https://github.com/ItzSrujan

LinkedIn:
https://www.linkedin.com/in/srujanpote/

---
