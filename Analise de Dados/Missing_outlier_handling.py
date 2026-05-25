import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
file_path = "missing_outlier_data.csv"
df = pd.read_csv(file_path)

# Display initial dataset information
print("Initial Data Overview:")
print(df.info())
print("\nSummary Statistics:")
print(df.describe())

# **1. Identifying Missing Values**
print("\nMissing Values per Column:")
print(df.isnull().sum())

# **2. Handling Missing Values**
# Fill missing values in numerical features with their mean
for col in ["Age", "AnnualIncome", "PurchaseAmount"]:
    df[col].fillna(df[col].mean(), inplace=True)

# Fill missing values in categorical features with mode
for col in ["LoyaltyScore"]:
    df[col].fillna(df[col].mode()[0], inplace=True) #mode()[0] returns the most frequent value the 0 is there in case there are multiple modes

print("\nMissing Values After Handling:")
print(df.isnull().sum())

# **3. Identifying Outliers using IQR Method**

#  Boxplot Before Outlier Handling
plt.figure(figsize=(12, 6))
sns.boxplot(data=df[["Age", "AnnualIncome", "PurchaseAmount"]])
plt.title("Boxplot Before Outlier Handling")
plt.show()

def detect_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return data[(data[column] < lower_bound) | (data[column] > upper_bound)]

outliers = {}

for col in ["Age", "AnnualIncome", "PurchaseAmount"]:
    outliers[col] = detect_outliers_iqr(df, col)
    print(f"\nOutliers in {col}:")
    print(outliers[col].head(10))  # Display a few outliers

# **4. Handling Outliers**
# Capping outliers to IQR thresholds
for col in ["Age", "AnnualIncome", "PurchaseAmount"]:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)

print("\nDataset After Handling Outliers:")
print(df.describe())

# **5. Visualization of Outliers Before and After Handling**
plt.figure(figsize=(12, 6))
sns.boxplot(data=df[["Age", "AnnualIncome", "PurchaseAmount"]])
plt.title("Boxplot After Outlier Handling")
plt.show()

# Save cleaned dataset
df.to_csv("missing_outlier_data_cleaned.csv", index=False)
print("Cleaned dataset saved as 'missing_outlier_data_cleaned.csv'")
