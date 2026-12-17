# Customer Churn Prediction Using Machine Learning

## Project Overview

This project predicts whether a telecom customer is likely to leave a company's services using Machine Learning.

It includes data cleaning, Exploratory Data Analysis (EDA), model training, evaluation, and an interactive Streamlit dashboard.

## Objectives

- Analyze customer data.
- Clean and prepare the dataset.
- Perform Exploratory Data Analysis.
- Train and compare Machine Learning models.
- Improve model performance using GridSearchCV.
- Build an interactive prediction dashboard.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Machine Learning Models

1. Logistic Regression
2. Decision Tree
3. Random Forest

**Selected Model:** Tuned Logistic Regression

## Model Evaluation

| Metric | Score |
|---|---:|
| Accuracy | 74.10% |
| Precision | 50.78% |
| Recall | 78.61% |
| F1 Score | 61.70% |

## Model Evaluation Visualizations

### Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

### ROC Curve

![ROC Curve](images/roc_curve.png)

**ROC-AUC Score: 0.841 (84.1%)**

## Streamlit Dashboard

The interactive dashboard allows users to:

- Enter customer information.
- Predict customer churn.
- View estimated churn probability.
- Get business recommendations based on predictions.

## Project Structure

```text
Customer_Churn_Prediction/
├── data/
├── images/
├── app.py
├── train_model.py
├── compare_models.py
├── improve_model.py
├── evaluate_model.py
├── save_model.py
├── customer_churn_model.pkl
└── README.md
```

## How to Run

### Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn streamlit joblib
```

### Start the dashboard

```bash
streamlit run app.py
```

## Conclusion

This project demonstrates how Machine Learning can help businesses identify customers who may leave their services and support customer retention strategies.

**Developed using Python, Machine Learning and Streamlit.**
