# Databricks notebook source
# MAGIC %md
# MAGIC # Patient Readmission - Classification Model 

# COMMAND ----------

# MAGIC %md
# MAGIC ########0. Introduction (Problem statement)

# COMMAND ----------

# MAGIC %md
# MAGIC #######1. Import Libraries and Data Ingestion

# COMMAND ----------

pip install seaborn


# COMMAND ----------

# MAGIC %restart_python

# COMMAND ----------


# Importing libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Importing Machine learning libraries - train/test split
from sklearn.model_selection import train_test_split

# COMMAND ----------

# MAGIC %md
# MAGIC ########2. Data Ingestion

# COMMAND ----------

# Loading the patient readmission dataset

patients = spark.table(
    "patient_readmission.ml.data"
).toPandas()

display(patients)

# COMMAND ----------

# MAGIC %md
# MAGIC ###1: Data preprocessing and cleanup

# COMMAND ----------

# MAGIC %md
# MAGIC #########1. Data Inspection and Quality assesment

# COMMAND ----------

# Checking dataset dimensions (shape)

print("Rows:", patients.shape[0])
print("Columns:", patients.shape[1])

# COMMAND ----------

#See first 5 rows of dataset
patients.head()

# COMMAND ----------

# Check the column names provided by dataset
patients.columns.tolist()

# COMMAND ----------

# Check Data types of columns
patients.dtypes

# COMMAND ----------

# MAGIC %md
# MAGIC ###### all columns have appropriate data types 

# COMMAND ----------

# Check number of missing/ null values in the dataset
patients.isnull().sum()

# COMMAND ----------

# MAGIC %md
# MAGIC ###### I have no null value or missing values in my dataset

# COMMAND ----------

# Check for duplicated records
patients.duplicated().sum()

# COMMAND ----------

# MAGIC %md
# MAGIC ###### there are no duplicated records throughout the dataset, no need to handle multiple patient records for this dataset

# COMMAND ----------

# Checking readmission distribution/ target distribution
patients["Readmission"].value_counts()

# COMMAND ----------

#  Calculate distribtion percentage
patients["Readmission"].value_counts(normalize=True) * 100

# COMMAND ----------

# MAGIC %md
# MAGIC ###### Data Inspection findings
# MAGIC - This inspection revealed that the dataset contains 3,000 patient records and 10 columns. 
# MAGIC - No missing values or duplicate records were identified. 
# MAGIC - The data types were also found to be appropriate for the respective variables.
# MAGIC - The target variable, Readmission, contains 2,134 patients (71.13%) who were not readmitted and 866 patients (28.87%) who were readmitted. This indicates an imbalance in the target classes, which will be considered during model preparation and evaluation.

# COMMAND ----------

# MAGIC %md
# MAGIC ###2. Exploratory Data Analysis and Insights

# COMMAND ----------

# MAGIC %md
# MAGIC ######## Understanding the characteristics of the patients and investigating patterns associated with readmission

# COMMAND ----------

# MAGIC %md
# MAGIC ##########2.1 Understanding numerical data

# COMMAND ----------

# DBTITLE 1,Numerical Summary
# Summary statistics for numerical variables

patients.describe().T

# COMMAND ----------

# MAGIC %md
# MAGIC ** Summary of average numerical values**
# MAGIC - Age: The average patient is approximately 53 years old. The dataset includes adults aged 18 to 89.
# MAGIC - Length of Stay: Patients stayed for an average of approximately 15 days.
# MAGIC - Number of Diagnoses: Patients had approximately five diagnoses on average.
# MAGIC - Blood Pressure: The average recorded value is approximately 119.
# MAGIC - Blood Sugar: The average recorded value is approximately 134.
# MAGIC - Previous Admissions: Patients had approximately two previous admissions on average.

# COMMAND ----------

# DBTITLE 1,Identifying and Visualizing Numerical columns
# Identify numerical columns

numerical_cols = [
    "Age",
    "Length of Stay",
    "Number of Diagnoses",
    "Blood Pressure",
    "Blood Sugar Levels",
    "Previous Admissions"
]

display(numerical_cols)


# COMMAND ----------

# Visualize numerical variables distributions

for col in numerical_cols:
    
    plt.figure(figsize=(7, 4))

    sns.histplot(
        data=patients,
        x=col,
        kde=True
    )

plt.title(f'Distribution of {col}')
plt.xlabel(col)
plt.ylabel('Frequency')

plt.tight_layout()
plt.show()

# COMMAND ----------

# Visualising potential outliers

plt.figure(figsize=(14, 8))

for i, col in enumerate(numerical_cols, 1):
    plt.subplot(2, 3, i)
    sns.boxplot(y=patients[col])
    plt.title(col)

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ** Numerical visualization summary**
# MAGIC - There are no outliers in the numerical variables
# MAGIC Observations of frequency histograms
# MAGIC - All values of the different numerical variables/columns appear to be relatively evenly distributed across intervals
# MAGIC > 1. Age histogram 
# MAGIC > - ages range from 18 to 89, patient frequencies are relatively similar across the age intervals
# MAGIC > - no obvious right or left skew
# MAGIC > - dataset is not dominated by younger or older patients
# MAGIC
# MAGIC > 2. Length of Stay histogram 
# MAGIC > - stay ranges from 1 to 29 days, patient frequencies are relatively similar across the stay intervals
# MAGIC > - no obvious right or left skew
# MAGIC > - patients appear evenly distributed across different hospitalisation duration, no concentration of patients with very short or very long hospital stays.
# MAGIC
# MAGIC > 3. Blood Pressure histogram 
# MAGIC > - blood pressure values range from 60 to 180, bars have relatively similar heights
# MAGIC > - no obvious right or left skew
# MAGIC > - blood pressure measurements are not concentrated around one particular measurement but relatively evenly distributed
# MAGIC
# MAGIC > 4. Blood Sugar Levels histogram 
# MAGIC > - histogram appears relatively uniform, most interval have frequencies between approximately 175 and 230
# MAGIC > - no obvious right or left skew
# MAGIC > - measurements do not have obvious dominant concentration
# MAGIC
# MAGIC > 5. Number of diagnosis histogram 
# MAGIC > - number of diagnosis range from 1 to 9, frequencies are relatively similar across the age intervals
# MAGIC > - no obvious right or left skew
# MAGIC
# MAGIC > 1. Previous Admission histogram 
# MAGIC > - previous admissions range from 0 to 4, patient frequencies are relatively similar across the five values
# MAGIC > - no obvious right or left skew
# MAGIC

# COMMAND ----------

# Comparing numerical variables by readmission status

plt.figure(figsize=(15, 10))

for i, col in enumerate(numerical_cols, 1):
    plt.subplot(2, 3, i)
    sns.boxplot(data=patients, x="Readmission", y=col)
    plt.title(col)

plt.tight_layout()
plt.show()

# COMMAND ----------

# DBTITLE 1,Categorical Summary
# Summary of categorical variables

patients.describe(include="object")

# COMMAND ----------

# DBTITLE 1,Show unique values within the categorical data
# Unique readmission values
print(patients['Readmission'].unique())

# COMMAND ----------

# Unique gender values
print(patients['Gender'].unique())

# COMMAND ----------

# Unique admission type values
print(patients['Admission Type'].unique())

# COMMAND ----------

# MAGIC %md
# MAGIC **Each categorical column has two unique values**
# MAGIC - Gender: `Male` and `Female`
# MAGIC - Admission Type: `Elective` and `Emergency`
# MAGIC - Readmission: `No` and `Yes`
# MAGIC
# MAGIC **Most occuring values in each category**
# MAGIC
# MAGIC - Gender: Male patients are slightly more than Female patients by 55
# MAGIC - Admission: Elective admissions are more than Emergency admissions by 63
# MAGIC - Readmissions: Number of not readmitted patients are more than readmitted by 634 - imbalanced distribution

# COMMAND ----------

# DBTITLE 1,Check Categorical distributions
# See distribution of gender and admission type

print(patients["Gender"].value_counts())

print(patients["Admission Type"].value_counts())

print(patients["Readmission"].value_counts())

# COMMAND ----------

# DBTITLE 1,Visualize univariate distribution  of each categorical class

# Univariate analysis of Gender - Plot value count of Gender
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(6, 4))
sns.countplot(x='Gender', data=patients)
plt.title('Distribution of Gender')
plt.xlabel('Gender')
plt.ylabel('Count')
plt.show()

# COMMAND ----------

# Univariate analysis of Admission Type - Plot value count of Admission Type
plt.figure(figsize=(6, 4))
sns.countplot(x='Admission Type', data=patients)
plt.title('Distribution of Admission Type')
plt.xlabel('Admission Type')
plt.ylabel('Count')
plt.show()

# COMMAND ----------

# Univariate analysis of Readmission - Plot value count of Readmission
plt.figure(figsize=(6, 4))
sns.countplot(x='Readmission', data=patients)
plt.title('Distribution of Readmission')
plt.xlabel('Readmission')
plt.ylabel('Count')
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC **The gender and admission-type distributions are relatively balanced and as established during the initial inspection, readmission distribution is not balanced**

# COMMAND ----------

# DBTITLE 1,Visualize relationship between categorical feature variables by target
# Comparing categorical variables (gender and readmission type) by readmission

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.countplot(data=patients, x="Gender", hue="Readmission", ax=axes[0])
axes[0].set_title("Gender vs Readmission")

sns.countplot(data=patients, x="Admission Type", hue="Readmission", ax=axes[1])
axes[1].set_title("Admission Type vs Readmission")

plt.tight_layout()
plt.show()

# COMMAND ----------

# DBTITLE 1,Calculating readmission rates by categorical variables
#  Readmission rates by Gender

gender_rate = pd.crosstab(
    patients["Gender"],
    patients["Readmission"],
    normalize="index"
) * 100

print("Readmission rate by Gender:")
display(gender_rate)

# COMMAND ----------

#  Readmission rates by Admission Type

admission_rate = pd.crosstab(
    patients["Admission Type"],
    patients["Readmission"],
    normalize="index"
) * 100

print("Readmission rate by Admission Type:")
display(admission_rate)

# COMMAND ----------

# MAGIC %md
# MAGIC **Summary of categorical variables vs Readmission**
# MAGIC - The analysis indicates that male patients have a slightly higher readmission rate (29.52%) compared to female patients (28.17%).
# MAGIC - Similarly, elective admissions have a slightly higher readmission rate (29.37%) than emergency admissions (28.32%).
# MAGIC - However, the differences between the categories are relatively small. These variables will therefore be retained for further investigation during feature selection and model development.

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3. Feature Engineering - Binninng and Transformation
# MAGIC Creating useful features and transforming variables

# COMMAND ----------

# 1. Age groups
patients["Age_Group"] = pd.cut(
    patients["Age"],
    bins=[17, 39, 59, 100],
    labels=["Young Adult", "Middle Aged", "Older Adult"]
)

# 2. Length of stay categories
patients["Stay_Category"] = pd.cut(
    patients["Length of Stay"],
    bins=[0, 7, 14, 30],
    labels=["Short Stay", "Medium Stay", "Long Stay"]
)

# 3. Previous admissions categories
patients["Previous_Admission_Group"] = pd.cut(
    patients["Previous Admissions"],
    bins=[-1, 0, 1, 4],
    labels=["None", "One", "Multiple"]
)

patients.head()

# COMMAND ----------

# DBTITLE 1,# Remove Previous_Admission_Flag and keep Previous_Admission…
# Remove Previous_Admission_Flag and keep Previous_Admission_Group - They communicate overlapping information, and the three-category version preserves more detail
patients = patients.drop(columns=["Previous_Admission_Flag"], errors="ignore")

# COMMAND ----------

# Check distribution of engineered features

print(patients["Age_Group"].value_counts())
print(patients["Stay_Category"].value_counts())
print(patients["Previous_Admission_Group"].value_counts())

# COMMAND ----------

# MAGIC %md
# MAGIC ### 3. Feature Selection and Preparation
# MAGIC
# MAGIC Feature selection involves identifying relevant predictors that may contribute to the prediction of patient readmission. Statistical techniques will be used to investigate relationships between the independent variables (predictors) and the target variable, while also examining potential redundancy among predictors.
# MAGIC
# MAGIC The investigation will include point-biserial correlation, Chi-square testing, independent t-tests and Variance Inflation Factor (VIF).
# MAGIC Section Contents: 
# MAGIC 1. Separate X and y.
# MAGIC 2. Perform stratified train-test splitting.
# MAGIC 3. Encode categorical predictors.
# MAGIC 4. Conduct point-biserial and Chi-square feature selection.
# MAGIC 5. Investigate multicollinearity.
# MAGIC 6. Build baseline model

# COMMAND ----------

# MAGIC %md
# MAGIC %md
# MAGIC ########Feature Preparation

# COMMAND ----------

# Converting the target variable into binary format (encoding target and giving it a new variable)

patients["Readmitted_Binary"] = (
    patients["Readmission"] == "Yes"
).astype(int)

# COMMAND ----------

# DBTITLE 1,1. Separating X and y
# Separate features(X) from target(y)

# Selecting my predictors (independent variables/features)
X = patients.drop(columns=[
    "Patient ID", 
    "Readmission", 
    "Readmitted_Binary"])
display(X.head())

# Defining my target variable
y = patients["Readmitted_Binary"] # target has already been created and encoded and labelled readmission_binary
display(y.head())


# COMMAND ----------

# See structure of the seperated independent variables (X) and target (y)

print("Predictor shape:", X.shape)
print("Target shape:", y.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC The features and target structure retain exactly 3000 original patient records, the feature variables contain 8 original predictors (6 numerical, and 2 categorical), plus 3 engineered predictors, Patient Id has been excluded from the preparation as it does not serve a purpose in making meaningful patient readmission prediction. 

# COMMAND ----------

# Re-check target distribution
print("\nTarget distribution:")
print(y.value_counts())

print("\nTarget percentages:")
print(y.value_counts(normalize=True) * 100)

# COMMAND ----------

# MAGIC %md
# MAGIC - The target has been successfully converted/ encoded into a binary class of 0 = No and 1 = Yes
# MAGIC - The target distribution re-check still shows thath there is an imbalance that could potentially skew the predictions made by the model where case of inaccuracy may occur and the model may poorly predict minority class and favor the majority class,
# MAGIC - I will therefore stratify my train_test split to preserve the target distribution 

# COMMAND ----------

# Check Missing values in predictors

print("\nMissing values in predictors:")
print(X.isnull().sum())

# COMMAND ----------

# MAGIC %md
# MAGIC There are no missing values in predictors 

# COMMAND ----------

# DBTITLE 1,3.2 Train_Test_Split
# Splitting dataset into training and testing datasets

from sklearn.model_selection import train_test_split #library

# Perform stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# COMMAND ----------

# Verify split
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True) * 100)

# COMMAND ----------

# MAGIC %md
# MAGIC - My dataset has been successfully split into 80% training dataset (2400 records, and 11 predictors) and 20% testing dataset	(600 records, and 11)
# MAGIC - The dataset has approximately 29% readmitted patients and 71% non-readmitted patients:
# MAGIC > - Stratification ensures that both training and testing datasets maintain approximately the same proportions
# MAGIC > - This means the model will be trained and evaluated on distributions of the original dataset

# COMMAND ----------

# MAGIC %md
# MAGIC ########Feature Selection - Feature Investigations

# COMMAND ----------

# DBTITLE 1,3.3 Identifying numerical and categorical predictors for model
# Identifying numerical predictors/features
numerical_features  = X_train.select_dtypes(include= ['int64', 'float64']).columns.tolist()

# Display/ verify numerical predictors
print(numerical_features)

print("\nNumber of numerical features:", len(numerical_features))

# COMMAND ----------

# Identifying categorical predictors/features
categorical_features  = X_train.select_dtypes(include= ['object', 'category', 'bool']).columns.tolist()

# Display/ verify categorical predictors
print(categorical_features)

print("\nNumber of caterical features:", len(categorical_features))

# COMMAND ----------

# MAGIC %md
# MAGIC - We have 6 numerical features, 8 categorical features, and 0 binary features in the original dataset. This means we can conduct feature selection without unnecessarily complicating the preprocessing, i.e. we can conduct statistical investigations on the original predictors usiing Chi-test and Point-Biserial techniques on all 11 of these predictors.

# COMMAND ----------

# DBTITLE 1,3.4  Statistical Tests - Looking for individual feature relationships
# Import statistical test libraries and functions to investigate the relationship between the numerical and categorical predictors with the target

from scipy.stats import pointbiserialr
from scipy.stats import chi2_contingency

# COMMAND ----------

# MAGIC %md
# MAGIC **Point-Biserial Correlation**
# MAGIC
# MAGIC Measuring the strength and direction of the relationship between a continuous numerical variable and a binary target variable.

# COMMAND ----------

# Running the Point-Biserial test for the 6 numerical features against the binary target (Readmission_binary)

numerical_cols = X_train.select_dtypes(include="number").columns

results = []

for column in numerical_features:

    r, p_value = pointbiserialr(
        X_train[column],
        y_train
    )

    results.append({
        'Feature': column,
        'Correlation': r,
        'P_Value': p_value
    })

point_biserial_results = pd.DataFrame(results)

point_biserial_results['Significant'] = (
    point_biserial_results['P_Value'] < 0.05
)

point_biserial_results.sort_values(
    by='Correlation',
    key=abs,
    ascending=False
)


# COMMAND ----------

# MAGIC %md
# MAGIC Overall: All six correlation coefficients are very close to zero, this indicate a weak linear association between them and the binary readmission target
# MAGIC - Age has the strongest positive correlation, but it is still extremely weak.
# MAGIC - Length of Stay and Blood Sugar Levels also have very weak positive correlations.
# MAGIC - Previous Admissions has a very weak negative correlation.
# MAGIC - Blood Pressure has almost no linear association with readmission

# COMMAND ----------

# Visualize point-biserial correlation results

# Sort features by correlation
plot_data = point_biserial_results.sort_values('Correlation')

plt.figure(figsize=(10, 5))

plt.barh(
    plot_data['Feature'],
    plot_data['Correlation']
)

# Add zero reference line to give us baseline for interpreting the direction of each relationship between -1 and +1
plt.axvline(x=0, linestyle='--')

plt.title('Point-Biserial Correlation with Readmission')
plt.xlabel('Correlation Coefficient')
plt.ylabel('Numerical Features')

# Display correlation values
for i, value in enumerate(plot_data['Correlation']):
    plt.text(
        value,
        i,
        f' {value:.4f}',
        va='center'
    )

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Summary Interpretation of Point-Biserial test:
# MAGIC - Positive correlation:	Higher feature values are associated with readmission (1)
# MAGIC - Negative correlation:	Higher feature values are associated with non-readmission (0)
# MAGIC - Correlation near 0: Weak linear association
# MAGIC - P-value below 0.05: Statistically significant evidence of an association
# MAGIC - All P-values are above 0.05: this means that there is no statistically significant evidence of association
# MAGIC
# MAGIC **NB:**
# MAGIC - Correlation measures association, not causation
# MAGIC - Statistical significance does not necessarily mean a strong relationship
# MAGIC - I won't automatically discard a feature based on this test alone
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC **Chi-square test**
# MAGIC Investigating the categorical predictors:
# MAGIC - Gender
# MAGIC - Admission Type
# MAGIC
# MAGIC Purpose: Determining whether there is a statistically significant association between two categorical variables - etablishing whether Gender and Admission Type have statistically significant associations with Readmission.

# COMMAND ----------

# Investigating whether each categorical predictor is associated with readmission

results = []

for column in categorical_features:

    # Create contingency table
    table = pd.crosstab(X_train[column], y_train)

    # Chi-square test
    chi2, p_value, dof, expected = chi2_contingency(table)

    # Calculate Cramer's V
    n = table.to_numpy().sum()
    rows, cols = table.shape

    cramers_v = np.sqrt(
        chi2 / (n * min(rows - 1, cols - 1))
    )

    # Store results
    results.append({
        'Feature': column,
        'Chi2': chi2,
        'P_Value': p_value,
        'Cramers_V': cramers_v
    })

# Create results dataframe
chi_square_results = pd.DataFrame(results)

# Add significance indicator
chi_square_results['Significant'] = (
    chi_square_results['P_Value'] < 0.05
)

# Sort by Cramer's V
chi_square_results = chi_square_results.sort_values(
    by='Cramers_V',
    ascending=False
)

chi_square_results


# COMMAND ----------

# MAGIC %md
# MAGIC **Chi-square Test and Cramér's V Findings**
# MAGIC
# MAGIC - The Chi-square test and Cramér's V were used to examine the relationship between categorical predictors and patient readmission.
# MAGIC - Admission Type recorded a Chi-square statistic of 2.4937, a p-value of 0.1143 and a Cramér's V of 0.0322. Gender recorded a Chi-square statistic of 1.0156, a p-value of 0.3136 and a Cramér's V of 0.0206.
# MAGIC - Both features demonstrated negligible associations with the target variable, with neither showing statistical significance at the 0.05 level.
# MAGIC - Admission Type showed a slightly stronger association compared to Gender, although both relationships were very weak.

# COMMAND ----------

# MAGIC %md
# MAGIC **Multicollineatity Test - VIF**
# MAGIC
# MAGIC Variance Inflation Factor - help identify multicollinearity within the numerical predictors, where two or more independent variables have overlapping information or are highly correlated with each other
# MAGIC VIF result interpretation:
# MAGIC emember:
# MAGIC - VIF = 1 indicates virtually no multicollinearity.
# MAGIC - VIF between 1 and 5 is generally acceptable.
# MAGIC - VIF above 5 may require investigation.
# MAGIC - VIF above 10 indicates potentially serious multicollinearity.

# COMMAND ----------

# DBTITLE 1,Install statsmodels for VIF
# MAGIC %pip install statsmodels

# COMMAND ----------

# DBTITLE 1,3.5 Multicollinearity Investigation - Redundancy Check
# Import redundancy check library
from statsmodels.stats.outliers_influence import variance_inflation_factor

# COMMAND ----------

# Select numerical features only from training data
numeric_features = X_train.select_dtypes(include=np.number)

# Calculate VIF
vif_data = pd.DataFrame()

vif_data["Feature"] = numeric_features.columns

vif_data["VIF"] = [
    variance_inflation_factor(numeric_features.values, i)
    for i in range(numeric_features.shape[1])
]

vif_data.sort_values(by="VIF", ascending=False)

# COMMAND ----------

# MAGIC %md
# MAGIC - I used the training predictors (X_traun) only, and excluded categorical engineered features because VIF here is being calculated on the numerical predictors. I also excluded Patient ID and the target variable
# MAGIC - The VIF data results indicate that there's no multicollinearity between the independent numerical variables as they are all very close to one 
# MAGIC - This mean that each variable provides relatively independent information, and none requires removal based on the VIF results.
# MAGIC - Therefore, all six original numerical predictors will be retained for further analysis and model development.

# COMMAND ----------

# MAGIC %md
# MAGIC **Mutual Information**
# MAGIC
# MAGIC Mutual Information measures how much information one variable provides about another. In this case, how much does each patient feature provide when predicting Readmssion.
# MAGIC - MI can identify both linear and nonlinear statistical dependencies between predictors and the target (unlike previous tests)
# MAGIC - This is useful becaue a feature might have a weak linear correlation with  a target (readmission) but still contain useful predictive information, which is what we are looking for in Feature Selection
# MAGIC This is useful because a feature might have a very weak individual correlation with readmission but still contain predictive information.
# MAGIC - In this test, I willl apply MI to both numerical and categorical engineered features, using the training data only 
# MAGIC
# MAGIC

# COMMAND ----------

# DBTITLE 1,3.6 Mutual Information Investigation
# Import MI necessary libraries 
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OrdinalEncoder

# COMMAND ----------

# DBTITLE 1,Mutual Information Analysis/ Calculation
# Prepare a copy of training predictors - preeserve the original training data by creating copy()
X_mi = X_train.copy()

# Identify categorical features that need encoding
categorical_cols = X_mi.select_dtypes(
    include=["object", "category"]
).columns

# Encode categorical features - Convert categories into numerical codes
X_mi[categorical_cols] = OrdinalEncoder().fit_transform(
    X_mi[categorical_cols]
)

# Identify discrete and continuous features - tell the algorithm which features are categorical
discrete_features = X_train.columns.isin(categorical_cols)

# Calculate Mutual Information scores
mi_scores = mutual_info_classif(
    X_mi,
    y_train,
    discrete_features=discrete_features,
    random_state=42
)

# Create results table
mi_results = pd.DataFrame({
    "Feature": X_train.columns,
    "MI_Score": mi_scores
})

# Sort by importance
mi_results = mi_results.sort_values(
    by="MI_Score",
    ascending=False
)

mi_results

# COMMAND ----------

# MAGIC %md
# MAGIC Note:
# MAGIC - Higher score = more information about readmission.
# MAGIC - Lower score = less information about readmission.
# MAGIC - Zero = no detected statistical dependence
# MAGIC
# MAGIC All the MI scores are very close to zero, this suggests that none of the individual predictors provides much information about the readmission target according to this calculation.
# MAGIC - Blood Sugar Levels ranks highest at 0.0025, but its score is still extremely small, indicating no detected statistical dependence
# MAGIC - Although no predictor demonstrates strong individual information gain, these results alone are not sufficient grounds for removing features, as variables may contribute through interactions or nonlinear relationships when used in predictive models

# COMMAND ----------

# MAGIC %md
# MAGIC **Encoding Categorical Data for Model**
# MAGIC - OneHotEncoder will be used to convert the categorical variables in the training dataset into numerical variables 
# MAGIC - Then build a Rnadom Forest Classifier based on the encoded variables
# MAGIC > - Random Forest uses decision trees. Trees split data based on feature values rather than calculating distances between observations. Therefore, standardisation or normalisation is unnecessary.

# COMMAND ----------

# MAGIC %md
# MAGIC

# COMMAND ----------

# Check data types of training features
X_train.dtypes

# COMMAND ----------

# MAGIC %md
# MAGIC - These results show that the categorical training variables have not encoded and need to be a they appear as object (Gender and Admission Type), and the engineered features (Age_Group, Stay_Category, and Previoius_Admission_Group)

# COMMAND ----------

# DBTITLE 1,3.6 Encoding
from sklearn.preprocessing import OneHotEncoder

# Identify categorical columns
categorical_cols = X_train.select_dtypes(
    include=['object', 'category']
).columns

# Create encoder
encoder = OneHotEncoder(
    handle_unknown='ignore',
    sparse_output=False
)

# Fit on training data
X_train_cat = encoder.fit_transform(
    X_train[categorical_cols]
)

# Transform testing data
X_test_cat = encoder.transform(
    X_test[categorical_cols]
)

# COMMAND ----------

# DBTITLE 1,Preprocessing
# Get numerical columns
X_train_num = X_train.select_dtypes(include=['number'])
X_test_num = X_test.select_dtypes(include=['number'])

# Combine numerical and categorical features
X_train_encoded = pd.concat([
    X_train_num.reset_index(drop=True),
    pd.DataFrame(X_train_cat, columns=encoder.get_feature_names_out(categorical_cols))
], axis=1)

X_test_encoded = pd.concat([
    X_test_num.reset_index(drop=True),
    pd.DataFrame(X_test_cat, columns=encoder.get_feature_names_out(categorical_cols))
], axis=1)

print("Training shape:", X_train_encoded.shape)
print("Testing shape:", X_test_encoded.shape)

# COMMAND ----------

#Verify results and check if missing values have been introduced
print(X_train_encoded.dtypes)
print("Missing values:", X_train_encoded.isnull().sum().sum())

# COMMAND ----------

# MAGIC %md
# MAGIC - Categorical variables have been encoded and no new missing value has been introduced during the process

# COMMAND ----------

# MAGIC %md
# MAGIC ### 4. Model Building and Evaluation

# COMMAND ----------

# MAGIC %md
# MAGIC **4.1 Random Forest Classifier - Creating a Baseline model**
# MAGIC - Creating a Random Forest classifier
# MAGIC - Using the default parameters as our starting point
# MAGIC - Training it using the 2,400 training records
# MAGIC - Allowing the model to learn patterns associated with patient readmission
# MAGIC
# MAGIC Steps:
# MAGIC - Train Random Forest
# MAGIC - Feature importance
# MAGIC - Classification report
# MAGIC - Confusion matrix
# MAGIC

# COMMAND ----------

# DBTITLE 1,Training Baseline Model
# Import Random Forest
from sklearn.ensemble import RandomForestClassifier

# COMMAND ----------

# Create baseline model
rf_model = RandomForestClassifier(random_state=42)

# Train the model
rf_model.fit(X_train_encoded, y_train)

print("Random Forest model trained successfully!")

# COMMAND ----------

# MAGIC %md
# MAGIC **Baseline Model Feature Importance Investigation**
# MAGIC
# MAGIC  - Using `feature_importance` to extract the importance score assigned to each feature by the trained Random Forest
# MAGIC

# COMMAND ----------

# DBTITLE 1,Feature Importance
# Extract feature importance
feature_importance = pd.DataFrame({
    'Feature': X_train_encoded.columns,
    'Importance': rf_model.feature_importances_
})

# Sort from highest to lowest
feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

feature_importance

# COMMAND ----------

# MAGIC %md
# MAGIC higher score means the feature contributed more to the model's tree-based splits.

# COMMAND ----------

# Visulaize feature_importance score

plt.figure(figsize=(10, 6))

plt.barh(
    feature_importance['Feature'],
    feature_importance['Importance']
)

plt.xlabel('Importance')
plt.ylabel('Features')
plt.title('Random Forest Feature Importance')
plt.gca().invert_yaxis()

plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC - There could be potential redundancy between original numerical variables and their engineered categories, for example, Age and Age_Group could contain the same thing further investigation on whether to keep both or remove one will be conducted 
# MAGIC - I will use a classification report to test the model on unseen data using:
# MAGIC > - Precision: How many predicted readmissions were actually readmissions?
# MAGIC > - Recall: How many actual readmissions did the model identify?
# MAGIC > - F1-score: Balance between precision and recall
# MAGIC > - Support: Number of actual observations in each class

# COMMAND ----------

# DBTITLE 1,Classification report
from sklearn.metrics import classification_report

# Make predictions
y_pred = rf_model.predict(X_test_encoded)

# Evaluate model
print(classification_report(y_test, y_pred))

# COMMAND ----------

# MAGIC %md
# MAGIC - The Random Forest has trained successfully, but its ability to identify patients who will be readmitted is currently very poor, the model performs well on accuracy for the majority 0 class (no readmission) more than it does for the 1 class
# MAGIC
# MAGIC Class 0 – No readmission
# MAGIC - Recall of 98% means the model identifies almost all patients who are not readmitted.
# MAGIC - F1-score of 0.83 indicates reasonably strong performance for this class.
# MAGIC Class 1 – Readmission
# MAGIC - Precision of 40% means that 40% of the patients predicted as readmitted actually belong to that class.
# MAGIC - Recall of 3% means the model identifies only a very small proportion of actual readmissions.
# MAGIC - F1-score of 0.06 indicates very poor performance.
# MAGIC
# MAGIC Since the target distribution is:
# MAGIC > - No readmission: 71%
# MAGIC > - Readmission: 29%
# MAGIC A model that simply predicts every patient as not readmitted would already achieve approximately 71% accuracy

# COMMAND ----------

# DBTITLE 1,Evaluate baseline using Confusion Matrix
# Import confusion_matrix 
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# COMMAND ----------

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No", "Yes"]
)

display.plot(cmap="Blues")
plt.title("Random Forest - Baseline Confusion Matrix")
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC **Confusion matrix result meaning:**
# MAGIC - The Random Forest baseline model favours patients who were not readmitted by predicting 97.5% as not predicted and 2.5% a predicted whereas the false negative is 167 
# MAGIC > - 418 True Negatives = Correctly predicted No i.e 69.67% of 600
# MAGIC > - 9 False Positives Predicted Yes, actually No i.e 1.5% of 600
# MAGIC > - 167 False Negatives Predicted No, actually Yes i.e. 27.83% of 600
# MAGIC > - 6 True Positives Correctly predicted Yes i.e. 1% of 600
# MAGIC - To be precise: the model predicts No for 418 + 167 = 585 patients, and Yes for 9 + 6 = 15 patients, so it predicts only 15 out of 600 patients as readmitted. This is a strong indication that we need to investigate class imbalance.
# MAGIC - The most concerning result is the 167 false negatives
# MAGIC - Out of 173 (167 + 6) patients who were actually readmitted, our model only identified 6
# MAGIC - That is why our recall for readmission is approximately 2.5% (6 + 9/ 600 = 2.5%)
# MAGIC
# MAGIC Next step is to balance the class

# COMMAND ----------

# MAGIC %md
# MAGIC **4.2 Random Forest – Class Imbalance**
# MAGIC
# MAGIC Creating a second Random Forest model, this time using class_weight='balanced'
# MAGIC - This will help give the minority class (Readmitted) more weight
# MAGIC - Looking to improve recall score from 0.03 and F1-score from 0.06
# MAGIC
# MAGIC Steps:
# MAGIC - Balanced Random Forest
# MAGIC - Classification report
# MAGIC - Confusion matrix

# COMMAND ----------

# DBTITLE 1,Balanced Random Forest
# Create balanced Random Forest uing original `rf_model` baseline
rf_balanced = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight='balanced'
)

# Train the model
rf_balanced.fit(X_train_encoded, y_train)

print("Balanced Random Forest trained successfully!")

# COMMAND ----------

# DBTITLE 1,Classification Report
# Evaluate the second baseline model

# Make predictions
y_pred_balanced = rf_balanced.predict(X_test_encoded)

# Evaluate model
print(classification_report(y_test, y_pred_balanced))

# COMMAND ----------

# MAGIC %md
# MAGIC The balanced model actually performed slightly worse than the original model at identifying readmissions.

# COMMAND ----------

# DBTITLE 1,Confusion Matrix
# Inspect balanced model's predictions

# Confusion matrix
cm_balanced = confusion_matrix(y_test, y_pred_balanced)

print("Balanced Random Forest:")
print(cm_balanced)

# Check predicted classes
print("\nPredicted class distribution:")
print(pd.Series(y_pred_balanced).value_counts())

# COMMAND ----------

# Create confusion matrix
cm_balanced = confusion_matrix(y_test, y_pred_balanced)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm_balanced,
    display_labels=["No", "Yes"]
)

display.plot(cmap="Reds")
plt.title("Random Forest - Balanced Baseline Confusion Matrix")
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC Even after applying class weighting:
# MAGIC - The model predicted four more patients as readmitted
# MAGIC - False positives increased from 9 to 14
# MAGIC - True positives actually decreased from 6 to 5
# MAGIC - False negatives increased from 167 to 168
# MAGIC So, class weighting did not improve our minority-class detection.
# MAGIC The model might be assigning probabilities to some actual readmissions that are below 0.5. For this, I will try another technique, **threshold tuning**

# COMMAND ----------

# MAGIC %md
# MAGIC **4.3 Probability Analysis and Threshold Tuning**
# MAGIC - Predicted probabilities
# MAGIC - Threshold evaluation

# COMMAND ----------

# DBTITLE 1,Inspect Predicted Probabilities
# Get probability of readmission
y_prob = rf_balanced.predict_proba(X_test_encoded)[:, 1]

# Inspect probability distribution
print(pd.Series(y_prob).describe())

# COMMAND ----------

# MAGIC %md
# MAGIC - Most predicted probabilities are relatively low, this could explain why the default threshold of 0.5 produced few poitive predictions, the Random Forest Classifier uses the default threshold of 0.5 and at this point we can't tell if the model is able to differentiate between the two classes effectively

# COMMAND ----------

# MAGIC %md
# MAGIC **Probability Analysis and Classification Threshold - Threshold Tuning/Evaluation** 
# MAGIC - split our training data into two parts:
# MAGIC > - 80% for training
# MAGIC > - 20% for validation
# MAGIC - Train validation model
# MAGIC - Get admission probabilities
# MAGIC 1. Probability prediction: Used predict_proba() to obtain each patient's probability of readmission.
# MAGIC 2. Threshold tuning: Tested different cut-off values (0.50, 0.40, 0.30, 0.25, 0.20 and 0.15).
# MAGIC 3. Threshold evaluation: Compared precision, recall and F1-score.
# MAGIC 4. Final threshold comparison: Evaluated 0.15 and 0.20 using the test set and their confusion matrices.
# MAGIC 5. Threshold selection: Identified 0.15 as our preferred candidate because it detects more actual readmissions.

# COMMAND ----------

# DBTITLE 1,Split Training data 80/20

# Split training data into training and validation sets

from sklearn.model_selection import train_test_split

X_fit, X_val, y_fit, y_val = train_test_split(
    X_train_encoded,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

print("Training shape:", X_fit.shape)
print("Validation shape:", X_val.shape)


# COMMAND ----------

# DBTITLE 1,Train Validation Model
# Train Random Forest on training subset

rf_validation = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight='balanced'
)

rf_validation.fit(X_fit, y_fit)

print("Validation model trained successfully!")


# COMMAND ----------

# DBTITLE 1,Get predicted probability of each patient
# Predict probability of readmission

y_val_prob = rf_validation.predict_proba(X_val)[:, 1]

# Inspect probability distribution
print(pd.Series(y_val_prob).describe())


# COMMAND ----------

# MAGIC %md
# MAGIC - 480 patients are evaluated 
# MAGIC - Average readmission probability is 28.39%
# MAGIC - The Standard deviation is 0.1066 and that is how spread out the probabilities are
# MAGIC -  The lowest predicted probability is 0.07
# MAGIC - The highest predicted probability is only 0.65, this suggests that the model is not particularly confident about many individual predictions
# MAGIC I will test if lowering the default threshold will improve the model in identifying more patients who are actually readmitted
# MAGIC

# COMMAND ----------

# DBTITLE 1,Compare classification thresholds

# Compare different classification thresholds

from sklearn.metrics import precision_score, recall_score, f1_score

thresholds = [0.5, 0.4, 0.3, 0.2]

for threshold in thresholds:

    y_val_pred = (y_val_prob >= threshold).astype(int)

    print(f"\nThreshold: {threshold}")
    print("Precision:", round(precision_score(y_val, y_val_pred), 3))
    print("Recall:", round(recall_score(y_val, y_val_pred), 3))
    print("F1-score:", round(f1_score(y_val, y_val_pred), 3))


# COMMAND ----------

# MAGIC %md
# MAGIC Threshold comparison results meaning: 
# MAGIC - At 0.50:
# MAGIC > - Recall is only 3.6%
# MAGIC > - The model misses almost all actual readmissions
# MAGIC - At 0.30:
# MAGIC > - Recall improves to 43.9%
# MAGIC > - Precision is 32.3%
# MAGIC > - We have a more balanced result
# MAGIC - At 0.20:
# MAGIC > - Recall increases to 81.3%
# MAGIC > - The model identifies considerably more actual readmissions
# MAGIC > - However, precision drops to 29.7%
# MAGIC The 0.20 threshold has the highest F1-score, meaning it provides the best precision-recall balance among the four thresholds tested
# MAGIC The lower the threshold the better the recall

# COMMAND ----------

# DBTITLE 1,Compare additional thresholds

# Compare additional classification thresholds

thresholds = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]

for threshold in thresholds:

    y_val_pred = (y_val_prob >= threshold).astype(int)

    print(f"\nThreshold: {threshold}")
    print("Precision:", round(precision_score(y_val, y_val_pred), 3))
    print("Recall:", round(recall_score(y_val, y_val_pred), 3))
    print("F1-score:", round(f1_score(y_val, y_val_pred), 3))


# COMMAND ----------

# MAGIC %md
# MAGIC - At 0.15, the model identifies most of the readmitted patients, almost all the actual readimission patients, but at 0.20 threshold, there is highest precision. The 0.15 threshold gives the best recall and could help mininmize missed readmissions, but could potentially give us false alarms and these would need careful conideration in a real hospital situation, so I'll compare the confusion matrices of both first befpre final prediction

# COMMAND ----------

# DBTITLE 1,0.15 Threshold
# Final predictions using 0.15 threshold

# Get predicted probabilities
y_test_prob = rf_balanced.predict_proba(X_test_encoded)[:, 1]

# Apply selected threshold
y_test_final = (y_test_prob >= 0.15).astype(int)

# Evaluate final model
print("Final Random Forest Model:")
print(classification_report(y_test, y_test_final))

# Confusion matrix
cm_final = confusion_matrix(y_test, y_test_final)

print("Final Confusion Matrix:")
print(cm_final)


# COMMAND ----------

# DBTITLE 1,0.20 Threshold
# Final predictions using 0.20 threshold

# Get predicted probabilities
y_test_prob_2= rf_balanced.predict_proba(X_test_encoded)[:, 1]

# Apply selected threshold
y_test_final = (y_test_prob_2 >= 0.20).astype(int)

# Evaluate final model
print("Final Random Forest Model:")
print(classification_report(y_test, y_test_final))

# Confusion matrix
cm_final = confusion_matrix(y_test, y_test_final)

print("Final Confusion Matrix:")
print(cm_final)


# COMMAND ----------

# MAGIC %md
# MAGIC **Comparison of Classification Thresholds (0.15 vs 0.20)**
# MAGIC
# MAGIC Two classification thresholds were evaluated to understand their impact on the Random Forest model's predictions.
# MAGIC
# MAGIC The threshold of 0.15 achieved a recall of approximately 92%, identifying 159 out of 173 actual readmissions, but generated 394 false positives.
# MAGIC
# MAGIC Increasing the threshold to 0.20 reduced false positives to 345 and improved specificity and overall accuracy. However, recall decreased to approximately 79%, with 37 actual readmissions incorrectly classified as non-readmissions.
# MAGIC
# MAGIC Although the 0.20 threshold reduced the number of false alarms, it also increased the number of missed readmissions.
# MAGIC
# MAGIC Considering the clinical context, prioritising the identification of patients at risk of readmission is important. Therefore, the 0.15 threshold may be preferable where minimising missed readmissions is the primary objective, provided the hospital can accommodate the additional follow-up assessments.
# MAGIC
# MAGIC The final threshold should be determined by balancing clinical risk, intervention capacity and the cost of false-positive and false-negative predictions.

# COMMAND ----------

# MAGIC %md
# MAGIC **4.4 Addressing Class Imbalance Using SMOTE**
# MAGIC
# MAGIC - Apply SMOTE to the training data only
# MAGIC - Train the model again
# MAGIC - Generate predictions
# MAGIC - Compare its performance against existing Random Forest model

# COMMAND ----------

# DBTITLE 1,Install imbalanced-learn for SMOTE
# MAGIC %pip install imbalanced-learn

# COMMAND ----------

# Import SMOTE
from imblearn.over_sampling import SMOTE

# COMMAND ----------

# DBTITLE 1,Ap[ply SMOTE
# Apply SMOTE to training data only
smote = SMOTE(random_state=42)

X_fit_smote, y_fit_smote = smote.fit_resample(
    X_fit, y_fit
)

# Check class distribution before and after SMOTE
print("Before SMOTE:")
print(y_fit.value_counts())

print("\nAfter SMOTE:")
print(pd.Series(y_fit_smote).value_counts())


# COMMAND ----------

# MAGIC %md
# MAGIC SMOTE generated 812 synthetic readmission records to balance the training dataset.
# MAGIC This means:
# MAGIC - Both classes now have equal representation.
# MAGIC - The model has more examples of readmitted patients to learn from.
# MAGIC - Your validation and test datasets remain unchanged

# COMMAND ----------

# DBTITLE 1,SMOTE balance Random Forest Model
# Create Random Forest model
rf_smote = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train using SMOTE-balanced data
rf_smote.fit(X_fit_smote, y_fit_smote)

print("SMOTE Random Forest trained successfully!")


# COMMAND ----------

# DBTITLE 1,Evaluate SMOTE model
# Make predictions
y_val_smote = rf_smote.predict(X_val)

# Evaluate model
print(classification_report(y_val, y_val_smote))


# COMMAND ----------

# MAGIC %md
# MAGIC - Although SMOTE balanced the data, it did not improve model performance 

# COMMAND ----------


# Confusion matrix
cm_smote = confusion_matrix(y_val, y_val_smote)

print("SMOTE Confusion Matrix:")
print(cm_smote)


# COMMAND ----------

# MAGIC %md
# MAGIC - SMOTE has not improved minority-class detection sufficiently, it has 128 missed readmissions and only 11 coorectly predicted readmissions

# COMMAND ----------

# MAGIC %md
# MAGIC **4.5 Training three classification algorithms**
# MAGIC    - Logistic Regression
# MAGIC    - Decision Tree
# MAGIC    - Random Forest

# COMMAND ----------

# MAGIC %md
# MAGIC ##########Logistic Regression Model

# COMMAND ----------

# Import model libraries
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# COMMAND ----------

# DBTITLE 1,Scaling
# Scale training and validation data
scaler = StandardScaler()

X_fit_scaled = scaler.fit_transform(X_fit)
X_val_scaled = scaler.transform(X_val)

# COMMAND ----------

# DBTITLE 1,Build Logistic Regression model
# Create Logistic Regression model
lr_model = LogisticRegression(
    class_weight='balanced',
    random_state=42,
    max_iter=1000
)

# Train model
lr_model.fit(X_fit_scaled, y_fit)

print("Logistic Regression trained successfully!")


# COMMAND ----------

# DBTITLE 1,Evaluate Logisitic Regression
# Make predictions
y_val_lr = lr_model.predict(X_val_scaled)

# Evaluate Logistic Regression
print("Logistic Regression Results:")
print(classification_report(y_val, y_val_lr))


# COMMAND ----------

# MAGIC %md
# MAGIC - Currently, compared to the SMOTE Regression, the Logistic Regression is performing better with 47% recall compared to 8% recall from SMOTE, although it has a low precission score
# MAGIC - And yes, I use the validation training dataset (split of X_train) to help create more opportunities for model evaluation and therefore helping the model make predicitions on it beyond what it has learned and then I'll use the testing data for the final model  

# COMMAND ----------

# MAGIC %md
# MAGIC #########Decision Tree Classifier

# COMMAND ----------

# Import Decision Tree
from sklearn.tree import DecisionTreeClassifier

# COMMAND ----------

# DBTITLE 1,Build decision tree
# Create Decision Tree model
dt_model = DecisionTreeClassifier(
    class_weight='balanced',
    random_state=42
)

# Train the model
dt_model.fit(X_fit, y_fit)

print("Decision Tree trained successfully!")


# COMMAND ----------

# DBTITLE 1,Evaluate Decision Tree Model
# Make predictions
y_val_dt = dt_model.predict(X_val)

# Evaluate Decision Tree
print("Decision Tree Results:")
print(classification_report(y_val, y_val_dt))


# COMMAND ----------

# MAGIC %md
# MAGIC - Logistic Regression identifies more readmitted patients (47%)
# MAGIC - Decision Tree produces fewer false alarms relative to its positive predictions
# MAGIC - Both have the same F1-score for readmission.
# MAGIC For a hospital scenario, Logistic Regression currently has an advantage in recall. However, neither model is particularly strong yet.

# COMMAND ----------

# MAGIC %md
# MAGIC ########Random Forest Classifier - Model comparison
# MAGIC - Using validation training set

# COMMAND ----------

# DBTITLE 1,Build RF model
# Create Random Forest model
rf_compare = RandomForestClassifier(
    n_estimators=100,
    class_weight='balanced',
    random_state=42
)

# Train using training data
rf_compare.fit(X_fit, y_fit)

print("Random Forest trained successfully!")


# COMMAND ----------

# DBTITLE 1,Evaluate Random Forest
# Make predictions
y_val_rf = rf_compare.predict(X_val)

# Evaluate Random Forest
print("Random Forest Results:")
print(classification_report(y_val, y_val_rf))


# COMMAND ----------

# MAGIC %md
# MAGIC - The model has the highest accuaracy score of 70%, but it is performing poorly at identifying the target class, it only idenntifies 4% of patients who actually got readmitted. Accuracyu alone will be misleading to work with the imbalanced dataset.

# COMMAND ----------

# MAGIC %md
# MAGIC #########XGBoost 

# COMMAND ----------

# DBTITLE 1,Install XGBoost
# MAGIC %pip install xgboost

# COMMAND ----------

# Import XGB Clasifier
from xgboost import XGBClassifier


# COMMAND ----------

# DBTITLE 1,Build/train XGB model
# Create XGBoost model
xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    random_state=42,
    eval_metric='logloss'
)

# Train the model
xgb_model.fit(X_fit, y_fit)

print("XGBoost trained successfully!")


# COMMAND ----------

# DBTITLE 1,Evaluate XGB model
# Make predictions
y_val_xgb = xgb_model.predict(X_val)

# Evaluate model
print("XGBoost Results:")
print(classification_report(y_val, y_val_xgb))


# COMMAND ----------

# MAGIC %md
# MAGIC

# COMMAND ----------

# Check XGBoost predicted classes
print(pd.Series(y_val_xgb).value_counts())


# COMMAND ----------

# MAGIC %md
# MAGIC XGBoost is heavily favouring the majority class (patients not readmitted). Although its accuracy is 69%, it completely misses the patients we are interested in identifying.

# COMMAND ----------

# MAGIC %md
# MAGIC - Class 0: XGBoost correctly identifies most patients who are not readmitted
# MAGIC - Class 1: It fails to correctly identify any of the 139 actual readmitted patients
# MAGIC - Accuracy: 69%, but this is misleading because the model performs extremely poorly on our minority class

# COMMAND ----------



# COMMAND ----------

# MAGIC %md
# MAGIC **4.6 Model Comparison - ROC AUC**
# MAGIC - Which model is better at distinguishing between the classes

# COMMAND ----------

# Import library
from sklearn.metrics import roc_auc_score

# COMMAND ----------

# Calculate ROC-AUC for each model
lr_auc = roc_auc_score(
    y_val, lr_model.predict_proba(X_val_scaled)[:, 1]
)

dt_auc = roc_auc_score(
    y_val, dt_model.predict_proba(X_val)[:, 1]
)

rf_auc = roc_auc_score(
    y_val, rf_compare.predict_proba(X_val)[:, 1]
)

xgb_auc = roc_auc_score(
    y_val,
    xgb_model.predict_proba(X_val)[:, 1]
)


print("Logistic Regression ROC-AUC:", round(lr_auc, 3))
print("Decision Tree ROC-AUC:", round(dt_auc, 3))
print("Random Forest ROC-AUC:", round(rf_auc, 3))
print("XGBoost ROC-AUC:", round(xgb_auc, 3))


# COMMAND ----------

# MAGIC %md
# MAGIC - Logistic Regression (0.467): Below the random classification baseline. Its ability to distinguish between the two classes is poor
# MAGIC - Decision Tree (0.548): Highest ROC-AUC, but only slightly better than random
# MAGIC - Random Forest (0.543): Very close to Decision Tree, also showing weak discrimination
# MAGIC - Decision Tree has the highest ROC-AUC and Logistic Regression identified more actual readmissions at the default threshold, I will use Decision Tree for the initial hyperparameter tuning, because it currently has the highest ROC-AUC.

# COMMAND ----------

# DBTITLE 1,Plot ROC AUC Curves

from sklearn.metrics import roc_curve, roc_auc_score

# Get prediction probabilities from each model
lr_prob = lr_model.predict_proba(X_val_scaled)[:, 1]
dt_prob = dt_model.predict_proba(X_val)[:, 1]
rf_prob = rf_compare.predict_proba(X_val)[:, 1]
xgb_prob = xgb_model.predict_proba(X_val)[:, 1]

# Calculate ROC curves
lr_fpr, lr_tpr, _ = roc_curve(y_val, lr_prob)
dt_fpr, dt_tpr, _ = roc_curve(y_val, dt_prob)
rf_fpr, rf_tpr, _ = roc_curve(y_val, rf_prob)
xgb_fpr, xgb_tpr, _ = roc_curve(y_val, xgb_prob)

# Plot ROC curves
plt.figure(figsize=(8, 6))

plt.plot(lr_fpr, lr_tpr, label='Logistic Regression')
plt.plot(dt_fpr, dt_tpr, label='Decision Tree')
plt.plot(rf_fpr, rf_tpr, label='Random Forest')
plt.plot(xgb_fpr, xgb_tpr, label='XGBoost')

# Random classification baseline
plt.plot([0, 1], [0, 1], linestyle='--', label='Random Guess')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()
plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC The dashed diagonal represents random guessing (ROC-AUC = 0.5). Ideally, we want our curves to move towards the top-left corner.
# MAGIC All the models are clustered quite close to the diagonal, this means that none of the four models currently demonstrates strong ability to distinguish between patients who will be readmitted and those who will not.
# MAGIC
# MAGIC Graph interpretation:
# MAGIC - Decision Tree (orange)- Generally performs slightly better than the other models.
# MAGIC - Random Forest (green) - Very close to Decision Tree, showing similar performance.
# MAGIC - XGBoost (red)- Performs slightly better than random guessing in some regions, but its overall discrimination is weak.
# MAGIC - Logistic Regression (blue) - Its curve is mostly below the random guessing line, indicating poor discrimination.

# COMMAND ----------

# MAGIC %md
# MAGIC **4.7 Hyperparameter Tuning – Decision Tree**
# MAGIC
# MAGIC - Testing different model settings to find a combination that improves performance using GridSearchCV

# COMMAND ----------

# Import GridSearchCV
from sklearn.model_selection import GridSearchCV

# COMMAND ----------

# Parameters to test
param_grid = {
    'max_depth': [3, 5, 10, None],
    'min_samples_split': [2, 5, 10]
}

# Create Decision Tree
dt_tuned = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='roc_auc'
)

# Train using training data
dt_tuned.fit(X_fit, y_fit)

print("Best parameters:", dt_tuned.best_params_)
print("Best ROC-AUC:", round(dt_tuned.best_score_, 3))


# COMMAND ----------


# Make predictions using the tuned model
y_val_tuned = dt_tuned.predict(X_val)

# Evaluate tuned model
print("Tuned Decision Tree Results:")
print(classification_report(y_val, y_val_tuned))


# COMMAND ----------

# MAGIC %md
# MAGIC ###5. Final model evaluation
# MAGIC
# MAGIC Evaluating Decision Tree model on the untouched test dataset. 
# MAGIC - The selected model (Decision Tree) is retrained using the training data and evaluated on the untouched test set. Performance is assessed using precision, recall, F1-score and the confusion matrix.
# MAGIC

# COMMAND ----------

# DBTITLE 1,Retrain model
# Retrain the selected Decision Tree
final_model = DecisionTreeClassifier(random_state=42)

final_model.fit(X_train_encoded, y_train)

print("Final model trained successfully!")


# COMMAND ----------

# DBTITLE 1,Evaluate model
# Make predictions on test data
y_test_pred = final_model.predict(X_test_encoded)

# Evaluate final model
print("Final Decision Tree Results:")
print(classification_report(y_test, y_test_pred))



# COMMAND ----------

# MAGIC %md
# MAGIC Overall accuracy is 60%.
# MAGIC
# MAGIC Looking at class 1 (readmitted):
# MAGIC - Precision (32%): Of the patients predicted as readmitted, 32% were actually readmitted.
# MAGIC - Recall (35%): The model identified 35% of the patients who were actually readmitted.
# MAGIC - F1-score (34%): This reflects the balance between precision and recall.
# MAGIC In practical terms, the model is identifying some readmissions, but missing approximately 65% of actual readmissions
# MAGIC
# MAGIC Compared to validation performance to the test performance, the results are relatively consistent, suggesting that performance on the test set is broadly similar to validation performance:
# MAGIC - Precision =  0.37 (validation),	0.32 (test)
# MAGIC - Recall = 0.32 (validation), 0.35 (test)
# MAGIC - F1-score = 0.34 (validation), 0.34 (test)

# COMMAND ----------

# Compare models using 5-fold cross-validation

from sklearn.model_selection import StratifiedKFold, cross_val_score

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Scale the full training set for Logistic Regression
X_train_scaled = scaler.transform(X_train_encoded)

# Evaluate each model
lr_scores = cross_val_score(lr_model, X_train_scaled, y_train, cv=cv, scoring='roc_auc')

dt_scores = cross_val_score(dt_model, X_train_encoded, y_train, cv=cv, scoring='roc_auc')

rf_scores = cross_val_score(rf_compare, X_train_encoded, y_train, cv=cv, scoring='roc_auc')

xgb_scores = cross_val_score(xgb_model, X_train_encoded, y_train, cv=cv, scoring='roc_auc')

# Display results
print("Logistic Regression:", round(lr_scores.mean(), 3), "+/-", round(lr_scores.std(), 3))
print("Decision Tree:", round(dt_scores.mean(), 3), "+/-", round(dt_scores.std(), 3))
print("Random Forest:", round(rf_scores.mean(), 3), "+/-", round(rf_scores.std(), 3))
print("XGBoost:", round(xgb_scores.mean(), 3), "+/-", round(xgb_scores.std(), 3))


# COMMAND ----------

# MAGIC %md
# MAGIC ### Cross-Validation Results Interpretation
# MAGIC
# MAGIC The Decision Tree achieved the highest mean ROC-AUC of 0.509, followed by XGBoost at 0.504 and Random Forest at 0.501. Logistic Regression recorded the lowest score of 0.493.
# MAGIC
# MAGIC However, all four models produced ROC-AUC scores close to 0.5, indicating weak discrimination between readmission classes. This suggests that none of the models currently performs substantially better than random guessing.
# MAGIC
# MAGIC The Decision Tree remains the strongest candidate based on its mean ROC-AUC, although its advantage over the other models is very small. Further evaluation and model improvement are necessary before drawing conclusions about its predictive performance.

# COMMAND ----------

# MAGIC %md
# MAGIC ######Confusion Matrix for Final model

# COMMAND ----------

# Create confusion matrix
cm_final = confusion_matrix(y_test, y_test_pred)

print("Final Confusion Matrix:")
print(cm_final)

# Visualise confusion matrix
sns.heatmap(cm_final, annot=True, fmt='d', cmap='Blues')

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Final Decision Tree Confusion Matrix")
plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC Out of 173 patients who were actually readmitted:
# MAGIC - 60 were correctly identified
# MAGIC - 113 were missed
# MAGIC This means the model identifies approximately 35% of actual readmissions. The biggest concern is the 113 false negativee because these are patients the model classified as not being readmitted when they actually were.
# MAGIC
# MAGIC A hospital might miss opportunities to provide additional follow-up or preventative care to these patients. So, the Decision Tree is able to identify some readmissions, but its performance is not strong enough for independent clinical decision-making.

# COMMAND ----------

# DBTITLE 1,Final ROC AUC on test set
# Calculate final ROC-AUC
y_test_prob = final_model.predict_proba(X_test_encoded)[:, 1]

final_auc = roc_auc_score(y_test, y_test_prob)

print("Final Decision Tree ROC-AUC:", round(final_auc, 3))


# COMMAND ----------

# MAGIC %md
# MAGIC The ROC AUC result of 0.527 indicates that the model has weak ability to distinguish between readmitted and non-readmitted patients, it is randomly classifies rather than making a perfect discrimination between the classes.

# COMMAND ----------

# MAGIC %md
# MAGIC ** Extract Feature importance from model**

# COMMAND ----------

# Get feature importance
importance = pd.Series(
    final_model.feature_importances_,
    index=X_train_encoded.columns
)

# Sort features by importance
importance = importance.sort_values(ascending=False)

print(importance.head(10))


# COMMAND ----------

# MAGIC %md
# MAGIC - Age contributes the most to the model's splitting decisions.
# MAGIC - Blood sugar levels and blood pressure are also important predictors.
# MAGIC - Length of stay and number of diagnoses contribute meaningfully.
# MAGIC - Gender and admission type have relatively low importance in this model.

# COMMAND ----------

# DBTITLE 1,Visualize features
# Plot top 10 important features
importance.head(10).sort_values().plot(kind='barh')

plt.title("Top 10 Important Features - Decision Tree")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.show()


# COMMAND ----------

# MAGIC %md
# MAGIC
# MAGIC ###6. Final Model Evaluation and Conclusion
# MAGIC
# MAGIC - The Decision Tree achieved an accuracy of 60% and a ROC-AUC of 0.527 on the unseen test dataset.
# MAGIC - For the readmitted class (Class 1), the model achieved a precision of 32%, recall of 35%, and F1-score of 34%.
# MAGIC - The confusion matrix showed that 60 readmitted patients were correctly identified, while 113 actual readmissions were missed.
# MAGIC - Although the model performed slightly better than random classification, its ability to identify readmitted patients remains limited.
# MAGIC - The results highlight the challenges of class imbalance and demonstrate why accuracy alone is insufficient when evaluating healthcare classification models.
# MAGIC - The model should therefore be considered an exploratory prediction tool rather than a clinically reliable decision-making system.
# MAGIC

# COMMAND ----------

# MAGIC %md
# MAGIC **6.1 Final Model Performance**
# MAGIC
# MAGIC The tuned Decision Tree was selected as the final model because it achieved the highest ROC-AUC among the four initial classification models.
# MAGIC
# MAGIC The model was evaluated using the unseen test dataset of 600 records.
# MAGIC
# MAGIC The final results were:
# MAGIC
# MAGIC - Accuracy: 60%
# MAGIC - Precision (Class 1): 32%
# MAGIC - Recall (Class 1): 35%
# MAGIC - F1-score (Class 1): 34%
# MAGIC - ROC-AUC: 0.527
# MAGIC
# MAGIC The model identified approximately 35% of actual patient readmissions. However, it failed to identify approximately 65% of actual readmissions.
# MAGIC
# MAGIC Although the model performed better than random guessing according to its ROC-AUC, its overall predictive performance remains weak.

# COMMAND ----------

# MAGIC %md
# MAGIC **6.2 Feature Importance**
# MAGIC
# MAGIC Feature importance analysis identified Age, Blood Sugar Levels, Blood Pressure, Length of Stay and Number of Diagnoses as the five most influential features in the Decision Tree model.
# MAGIC
# MAGIC Age had the highest importance score, followed by Blood Sugar Levels and Blood Pressure.
# MAGIC
# MAGIC These findings indicate that these variables contributed more to the model's predictions than the other included features.
# MAGIC
# MAGIC However, feature importance does not establish a causal relationship between these variables and patient readmission.

# COMMAND ----------

# MAGIC %md
# MAGIC **6.3 Model Limitations and Recommendations**
# MAGIC
# MAGIC **Limitations**
# MAGIC
# MAGIC 1. The model achieved a relatively low ROC-AUC of 0.527, indicating weak discrimination between the two classes.
# MAGIC 2. The recall for readmitted patients was only 35%, meaning that many actual readmissions were missed.
# MAGIC 3. The dataset contains an imbalance between readmitted and non-readmitted patients, which may affect model performance.
# MAGIC 4. The model requires further validation before it can be considered for practical hospital applications.
# MAGIC
# MAGIC **Recommendations**
# MAGIC
# MAGIC 1. Explore additional patient information and relevant clinical variables to improve predictive performance.
# MAGIC 2. Investigate alternative classification algorithms and more advanced approaches to handling class imbalance.
# MAGIC 3. Evaluate different classification thresholds to improve the identification of patients at risk of readmission.
# MAGIC 4. Validate the model using additional patient data before considering any real-world application.
# MAGIC
# MAGIC **Conclusion**
# MAGIC
# MAGIC The study demonstrated the application of machine learning classification techniques to patient readmission prediction.
# MAGIC
# MAGIC Although the Decision Tree was the best-performing candidate among the models evaluated, its predictive performance was not sufficiently strong for independent clinical decision-making.
# MAGIC
# MAGIC Further model development, testing and validation would therefore be necessary.