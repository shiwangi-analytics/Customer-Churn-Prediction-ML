# Customer Churn Prediction using Machine Learning

## Project Overview
Customer Churn Prediction is a Machine Learning project that predicts whether a customer is likely to leave a company's service.

For example, if many customers suddenly start switching from Airtel to Jio, a company can use customer churn prediction to identify customers who may leave in the future and offer them better plans or discounts to retain them.

## Problem Statement
Customer retention is important for every business. Losing customers affects revenue and growth.

This project uses Machine Learning to predict customer churn and help businesses make better decisions.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit

## Machine Learning Workflow
1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Selection
5. Feature Scaling
6. Model Training
7. Model Evaluation
8. Prediction using Streamlit

## Features Used
- Age
- Gender
- Tenure
- Monthly Charges

## Machine Learning Model
Support Vector Classifier (SVC) with RBF kernel and class balancing.

## Streamlit Web Application
The project includes an interactive Streamlit application where users can:
- Enter customer details.
- Predict whether a customer will churn.
- View prediction results.
- Track multiple predictions in a table.

## Project Structure
```text
Customer-Churn-Prediction-ML/
│
├── app.py
├── Customer_Churn_Prediction.ipynb
├── model.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
└── screenshots/
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/shiwangi-analytics/Customer-Churn-Prediction-ML.git
```

Navigate to the project folder:

```bash
cd Customer-Churn-Prediction-ML
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Project Goal
The main goal of this project is to understand customer behaviour and use Machine Learning to help businesses reduce customer churn.

## 📸 Project Screenshots

### 1. Customer Input Dashboard
![Customer Input Dashboard](screenshots/dashboard.png)

### 2. Prediction Dashboard & Churn Analysis
![Prediction Analysis](screenshots/analysis.png)

### 3. Customer Prediction History
![Prediction History](screenshots/History%20of%20analysis.png)



## Author
**Shiwangi**

GitHub: https://github.com/shiwangi-analytics
