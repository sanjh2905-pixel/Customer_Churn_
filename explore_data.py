import pandas as pd

df = pd.read_csv("data/Telco-Customer-Churn.csv")

print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nChurn Counts:")
print(df["Churn"].value_counts())

print("\nChurn Percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)

import matplotlib.pyplot as plt
import seaborn as sns

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.savefig("outputs/churn_distribution.png")
plt.show()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nData Types:")
print(df.dtypes)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

df = df.drop("customerID", axis=1)

print("\nUpdated Data Types:")
print(df.dtypes)

print("\nMissing values after cleaning:")
print(df.isnull().sum())