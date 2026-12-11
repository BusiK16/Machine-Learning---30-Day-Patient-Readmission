# Machine-Learning-30-Day-Patient-Readmission
A healthcare startup wants to know which patients are likely to return to hospital within 30 days of being discharged. You have been given their historical patient data. Your job is to clean it, explore it, choose the right predictors, build and tune a classification model in Python, and evaluate how well it works.

# Patient Readmission Prediction – Machine Learning Case Study

## 1. Project Overview

This project investigates the application of supervised machine learning to predict patient readmission within 30 days of hospital discharge.

Using historical patient admission data, the project explores patient and admission characteristics, identifies relevant predictive features, develops classification models and evaluates their ability to identify patients at risk of readmission.

The objective is to determine whether machine learning can support hospitals in identifying patients who may require additional follow-up care, potentially reducing avoidable readmissions and improving patient outcomes.

## 2. Problem Statement

Hospitals face challenges identifying patients at risk of readmission within 30 days of discharge, making it difficult to prioritise follow-up care and reduce avoidable readmissions.

This project investigates whether supervised machine learning can use patient and admission characteristics to predict 30-day readmission and support better-informed healthcare decisions.

## 3. Dataset Description

The project uses the supplied `Expanded_Patient_Readmission_Data_1.csv` dataset.

The dataset contains:
- 3,000 patient admission records.
- 10 original columns.
- One target variable: `Readmission`.

### Dataset Features

| Feature | Description |
|---|---|
| Patient ID | Unique admission identifier |
| Age | Patient age |
| Gender | Patient gender |
| Admission Type | Elective or Emergency |
| Length of Stay | Number of days spent in hospital |
| Number of Diagnoses | Number of recorded diagnoses |
| Blood Pressure | Blood pressure at admission |
| Blood Sugar Levels | Blood sugar reading |
| Previous Admissions | Number of previous admissions |
| Readmission | Whether the patient was readmitted within 30 days |

The target variable was used to develop a binary classification model.

## 4. Tools and Technologies

The project was developed using Python in Databricks.

**Libraries used:**
- Pandas – data manipulation and cleaning.
- NumPy – numerical operations.
- Matplotlib and Seaborn – data visualisation.
- Scikit-learn – preprocessing, feature selection, model development and evaluation.
- SciPy – statistical testing.
- XGBoost – gradient boosting classification.

## 5. Project Workflow

The project follows five main stages in accordance with the case study requirements.

### Task 1: Data Preprocessing

- Loaded and inspected the dataset.
- Examined data types, missing values and duplicates.
- Investigated data quality and consistency.
- Prepared categorical and numerical variables.
- Encoded categorical features.
- Separated predictors (X) from the target variable (y).
- Applied a stratified train/test split.
- Prepared features for modelling while avoiding data leakage.

### Task 2: Exploratory Data Analysis (EDA)

Exploratory analysis was conducted to understand the characteristics and distribution of the dataset.

The analysis included:
- Descriptive statistics.
- Target variable distribution.
- Numerical feature distributions.
- Categorical feature distributions.
- Outlier investigation.
- Relationships between predictors.
- Correlation analysis.

### Task 3: Feature Selection

Feature selection was performed to identify variables that could contribute to predicting patient readmission.

Methods included:
- Chi-square testing for categorical variables.
- Point-biserial correlation for numerical variables.
- Mutual information.
- Variance Inflation Factor (VIF) for multicollinearity investigation.
- Model-based feature importance.

The selected features were evaluated using statistical evidence and their relevance to the prediction objective.

### Task 4: Model Development

Several classification algorithms were developed and compared:

- Dummy Classifier (baseline).
- Logistic Regression.
- Decision Tree.
- Random Forest.
- XGBoost.

Stratified cross-validation was used to compare model performance using ROC-AUC.

Hyperparameter tuning was subsequently performed on the Decision Tree and Random Forest models using GridSearchCV.

The tuned Decision Tree achieved the highest cross-validation ROC-AUC among the compared models and was selected for final evaluation.

### Task 5: Model Evaluation

The selected model was evaluated using the untouched test dataset.

Evaluation included:
- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC.
- Confusion matrix.
- ROC curve.
- Precision-Recall curve.
- Training versus test performance comparison.

An additional decision threshold analysis was conducted using out-of-fold predictions from the training data to identify a threshold that improved the model's ability to identify readmissions.

## 6. Model Results

The tuned Decision Tree was selected based on its training-only cross-validation ROC-AUC of **0.531**.

The selected decision threshold was **0.20**.

### Final Test Results

| Metric | Result |
|---|---:|
| Accuracy | 0.405 |
| Precision | 0.290 |
| Recall | 0.734 |
| F1-score | 0.416 |
| ROC-AUC | 0.505 |

### Interpretation

The selected model achieved a recall of 0.734, indicating that it identified approximately 73.4% of actual readmission cases at the selected threshold.

However, its precision of 0.290 indicates that many predicted readmissions were false positives.

The ROC-AUC of 0.505 suggests that the model has very limited ability to distinguish between patients who are readmitted and those who are not.

These findings highlight the challenges of predicting patient readmission using the available features and demonstrate why multiple evaluation metrics are important, particularly when working with imbalanced classification data.

## 7. Feature Importance

The final Decision Tree identified the following features as important contributors to its predictions:

1. Blood Sugar Levels
2. Blood Pressure
3. Age
4. Length of Stay
5. Number of Diagnoses
6. Gender
7. Previous Admission Group
8. Admission Type
9. Previous Admissions
10. Stay Category
11. Age Group

Blood Sugar Levels and Blood Pressure recorded the highest feature importance values in the final model.

Feature importance reflects how the model uses variables when making predictions; it does not establish a causal relationship with readmission.

## 8. Limitations and Recommendations

The results indicate that the selected model has limited predictive discrimination despite achieving a relatively high recall at the selected threshold.

 Key limitations include:

- The dataset contains a limited number of patient admission records.
- The available predictors may not capture all factors influencing readmission.
- The model generates a relatively high number of false-positive predictions.
- The difference between training and test ROC-AUC indicates potential overfitting.

## 9. How to Run the Project

Clone or download the repository.

Open the notebook in Databricks or a compatible Jupyter environment.

Upload or make the supplied dataset available in the environment.

Update the dataset path in the notebook if necessary.

Run the notebook sequentially from the first cell to the last.

Review the outputs, visualisations and model evaluation results.

## 10. Conclusion

This project demonstrates the application of the machine learning workflow, from data preprocessing and exploratory analysis to feature selection, model development, hyperparameter tuning and final evaluation.

Although the selected Decision Tree demonstrated the ability to identify a proportion of actual readmission cases, its overall predictive performance was limited.

The project highlights the importance of data quality, appropriate feature selection, cross-validation, threshold selection and honest model evaluation when developing predictive solutions for healthcare applications.

## 11. Acknowledgements and References

BrightLearn – Machine Learning Case Study: Patient Readmission.

Pedregosa et al. (2011) – Scikit-learn: Machine Learning in Python.

Harris et al. (2020) – Array Programming with NumPy.

McKinney (2010) – Data Structures for Statistical Computing in Python.



Further investigation could include additional clinical and demographic variables, alternative modelling approaches, improved class imbalance strategies and validation using larger, representative hospital datasets.

The model should be considered an educational predictive exercise and should not replace clinical judgement or be used independently for healthcare decisions.

