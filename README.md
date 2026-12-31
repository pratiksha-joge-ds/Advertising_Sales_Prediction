# 📊 Advertising Sales Prediction & Marketing Budget Optimization

## 📌 Project Overview

This project uses Machine Learning to predict product sales based on advertising expenditure across three marketing channels: TV, Radio, and Newspaper.

It also explores hypothetical marketing budget allocation scenarios to identify combinations that produce higher model-predicted sales while keeping the total budget constant.

The project includes data analysis, visualization, multiple regression models, model evaluation, and an interactive Streamlit dashboard.

## 🎯 Project Objectives

- Analyze advertising expenditure and sales data.
- Understand the relationship between advertising channels and sales.
- Build and compare multiple Machine Learning regression models.
- Predict sales using a trained Random Forest model.
- Explore hypothetical advertising budget optimization scenarios.
- Develop an interactive Streamlit dashboard.

## 📂 Dataset

**Source:** [Advertising Dataset – Kaggle](https://www.kaggle.com/datasets/bumba5341/advertisingcsv)

The dataset contains 200 records and four columns:

| Feature | Description |
|---|---|
| TV | TV advertising expenditure |
| Radio | Radio advertising expenditure |
| Newspaper | Newspaper advertising expenditure |
| Sales | Product sales |

## 🛠️ Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- SciPy
- Joblib
- Streamlit
- Jupyter Notebook

## 🔍 Project Workflow

1. Data Collection and Inspection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Model Development and Comparison
6. Hyperparameter Tuning
7. Feature Importance Analysis
8. Marketing Budget Optimization
9. Interactive Dashboard Development

## 🤖 Machine Learning Models

The following models were evaluated:

- Linear Regression
- Ridge Regression
- Lasso Regression
- Decision Tree
- Random Forest
- Gradient Boosting

**Best Model:** Tuned Random Forest Regressor

### Model Performance

| Metric | Result |
|---|---:|
| MAE | 0.6289 |
| MSE | 0.5740 |
| RMSE | 0.7577 |
| R² Score | 0.9818 |

The tuned Random Forest model achieved an R² score of 98.18% on the test dataset.

## 📈 Feature Importance

| Feature | Importance |
|---|---:|
| TV | 62.47% |
| Radio | 36.21% |
| Newspaper | 1.31% |

TV advertising had the highest contribution to the model's predictions.

These values represent model feature importance, not causal effects.

## 💰 Marketing Budget Optimization

A hypothetical budget optimization analysis was performed using the trained Random Forest model.

- Historical average total budget: 200.86
- Model-suggested TV allocation: 150.65
- Model-suggested Radio allocation: 40.17
- Model-suggested Newspaper allocation: 10.04
- Model-predicted sales for the suggested allocation: 18.124

The analysis compares different channel allocations while maintaining a fixed total budget.

**Note:** These are model-based hypothetical estimates, not guaranteed sales outcomes or real-world ROI recommendations. The dataset does not contain profit, conversion, or campaign outcome data.

## 📊 Interactive Dashboard

🌐 **Live Dashboard:** [Click here to explore](https://advertising-sales-prediction-pratiksha.streamlit.app/)

💻 **GitHub Repository:** [View Source Code](https://github.com/pratiksha-joge-ds/Advertising_Sales_Prediction)

The Streamlit dashboard includes five sections:

1. Overview
2. Sales Prediction
3. Model Performance
4. Feature Importance
5. Marketing Optimization

### Dashboard Screenshots

**Overview**

![Overview](images/01_overview.png)

**Sales Prediction**

![Sales Prediction](images/02_sales_prediction.png)

**Model Performance**

![Model Performance](images/03_model_performance.png)

**Feature Importance**

![Feature Importance](images/04_feature_importance.png)

**Marketing Optimization**

![Marketing Optimization](images/05_marketing_optimization.png)

## 📁 Project Structure

```text
Advertising_Sales_Prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_Data_Inspection.ipynb
│   ├── 02_Model_Development.ipynb
│   └── 03_Marketing_Optimization.ipynb
│
├── models/
│   └── best_random_forest.pkl
│
├── reports/
│
├── dashboard/
│   └── app.py
│
├── images/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 How to Run the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/pratiksha-joge-ds/Advertising_Sales_Prediction.git 
```

### 2. Navigate to the project folder

```bash
cd Advertising_Sales_Prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

## 🔮 Future Improvements

- Experiment with additional regression algorithms.
- Explore more advanced optimization techniques.
- Evaluate the model on larger and more diverse datasets.
- Incorporate real-world campaign and profit data for business-level ROI analysis.

## 👩‍💻 Author

**Pratiksha Joge**

Data Science Student | Aspiring Data Science 

---

⭐ If you find this project interesting, feel free to explore the repository!