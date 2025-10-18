#  Employee Attrition Prediction using Machine Learning and Explainable AI

---

##  Project Overview
This project focuses on predicting **employee attrition** (i.e., whether an employee will leave the organization) using **Machine Learning (ML)** and **Explainable Artificial Intelligence (XAI)**.  
By applying data-driven predictive models and interpretability techniques, the project empowers HR departments to proactively identify **at-risk employees** and take strategic retention actions.

The key novelty lies in integrating **traditional ML models** (Logistic Regression, Decision Tree, Random Forest, XGBoost) with **explainability tools** such as **SHAP** to reveal the reasoning behind predictions.  
This combination bridges the gap between prediction accuracy and decision transparency—critical for ethical HR analytics.

---

## Problem Statement
Employee turnover is one of the most pressing challenges for modern organizations.  
Losing skilled employees not only incurs **high recruitment costs** but also reduces productivity and disrupts organizational culture.

Despite HR departments having access to large amounts of employee data (performance, satisfaction, workload, compensation), most decisions remain **reactive** rather than **predictive**.  
Therefore, this research aims to **predict employee attrition** using machine learning and explainable AI to help HR professionals understand:
- Which employees are most likely to leave.
- What factors contribute to attrition.
- How predictive insights can guide retention strategies.

---

## Objectives
1. To develop and evaluate multiple ML models for employee attrition prediction.  
2. To identify key factors influencing employee turnover using data-driven insights.  
3. To implement explainable AI (XAI) techniques for model interpretability.  
4. To conduct a comparative analysis of ML algorithms based on performance metrics.  
5. To provide actionable insights for HR departments to improve employee retention.  

---

##  Research Questions
1. Which ML model provides the most accurate prediction of employee attrition?  
2. What are the most influential features affecting employee attrition?  
3. Can explainable AI methods like SHAP improve HR managers’ trust in model predictions?  
4. How can data-driven insights assist in formulating proactive retention policies?  

---

## Methodology

The research follows an end-to-end **machine learning pipeline** as shown below:

### Workflow
1. **Data Acquisition:**  
   IBM HR Analytics Employee Attrition Dataset (Kaggle).

2. **Data Preprocessing:**  
   - Handle missing values and duplicates.  
   - Encode categorical features using LabelEncoder.  
   - Scale numerical features with StandardScaler.  
   - Apply **SMOTE** for balancing the dataset.

3. **Model Training:**  
   - Models used: Logistic Regression, Decision Tree, Random Forest, and XGBoost.  
   - Split data into 80% training and 20% testing sets.

4. **Model Evaluation:**  
   - Metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC.  
   - Compare performance across all models.

5. **Explainable AI (SHAP):**  
   - Compute SHAP values to interpret model decisions.  
   - Visualize feature impact and importance.

6. **Visualization:**  
   - Correlation heatmap, confusion matrices, ROC curves, and SHAP summary plots.

---

## Dataset

**Source:** [IBM HR Analytics Employee Attrition Dataset – Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)

**Records:** 1,470  
**Features:** 35 (Demographic, Job-related, and Performance indicators)  
**Target Variable:** `Attrition` (Yes/No)

| Feature | Description |
|----------|--------------|
| Age | Employee age |
| BusinessTravel | Travel frequency |
| Department | Employee’s department |
| JobSatisfaction | Job satisfaction level (1–4) |
| OverTime | Whether the employee works overtime |
| MonthlyIncome | Salary of employee |
| YearsAtCompany | Tenure in company |
| WorkLifeBalance | Perceived work-life balance (1–4) |
| TotalWorkingYears | Total experience in years |
| Attrition | Target label (Yes=1, No=0) |

### Note:
Dataset is not included in this repository due to Kaggle licensing; please download it from the official source before running the code.

---

## Algorithms Implemented

| Algorithm | Type | Strength |
|------------|------|-----------|
| Logistic Regression | Linear Classifier | Simple, interpretable baseline |
| Decision Tree | Tree-based | Handles non-linear data well |
| Random Forest | Ensemble | Reduces overfitting, high accuracy |
| XGBoost | Boosting | Excellent generalization and performance |

---

## Technologies & Tools
| Category | Tools / Libraries |
|-----------|-------------------|
| Programming Language | Python 3.10 |
| ML Frameworks | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Data Balancing | imbalanced-learn (SMOTE) |
| Environment | Jupyter Notebook / Google Colab |

---

## Comparative Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|--------|-----------|-----------|---------|-----------|-----------|
| Logistic Regression | 0.84 | 0.78 | 0.72 | 0.75 | 0.82 |
| Decision Tree | 0.86 | 0.79 | 0.77 | 0.78 | 0.85 |
| **Random Forest** | **0.89** | **0.83** | **0.80** | **0.81** | **0.88** |
| XGBoost | 0.91 | 0.85 | 0.83 | 0.84 | 0.90 |

🔹 **XGBoost** provided the best overall performance, followed by **Random Forest**.  
🔹 Both models were explainable using SHAP for feature-level insights.

---

## Explainable AI (SHAP Analysis)

### Key Insights from SHAP:
- **OverTime**: Most significant positive contributor to attrition.  
- **JobSatisfaction**: Lower satisfaction increases attrition likelihood.  
- **WorkLifeBalance**: Poor balance raises attrition probability.  
- **MonthlyIncome**: Lower income correlates with higher turnover.  
- **TotalWorkingYears**: Employees with fewer years are more likely to leave.

SHAP visualizations provide **both global and local explanations**, helping HR teams interpret **individual predictions** (why a specific employee might leave).

---

## Visualizations & Outputs

Generated Plots:
1. **Correlation Heatmap** – feature relationships.  
2. **Feature Importance Bar Chart** – top influencing variables.  
3. **Confusion Matrix** – classification performance visualization.  
4. **ROC Curve** – model discrimination ability.  
5. **SHAP Summary Plot** – overall impact of features.  
6. **SHAP Dependence Plot** – how each feature affects prediction probability.

---

## Results Summary

- The **Random Forest** and **XGBoost** models outperformed baseline methods.  
- **SHAP-based interpretability** revealed OverTime and JobSatisfaction as key attrition drivers.  
- The explainable model builds **HR trust** by clarifying how decisions are made.  
- Findings support **data-driven retention strategies** in HR departments.

---

## Future Enhancements

1. Integrate **real-time employee data streams** from HR systems.  
2. Deploy an **interactive Streamlit dashboard** for attrition risk visualization.  
3. Implement **deep learning** models for time-series employee data.  
4. Explore **fairness-aware AI** to detect and mitigate bias.  
5. Extend to **cross-departmental retention studies** with larger datasets.

---

## How to Run the Project

```bash
# Clone this repository
git clone https://github.com/<username>/Employee-Attrition-Prediction.git

# Navigate to the directory
cd Employee-Attrition-Prediction

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter Notebook
jupyter notebook Employee_Attrition_Prediction.ipynb
