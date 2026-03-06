import pandas as pd

# Load dataset
df = pd.read_excel("online_retail_II.xlsx")

# Clean data
df = df.dropna(subset=["Customer ID"])
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Create Year-Month column
df["InvoiceMonth"] = df["InvoiceDate"].dt.to_period("M")

# First purchase month per customer
first_purchase = df.groupby("Customer ID")["InvoiceMonth"].min()
df["CohortMonth"] = df["Customer ID"].map(first_purchase)

# Cohort Index (months since first purchase)
df["CohortIndex"] = (
    (df["InvoiceMonth"].dt.year - df["CohortMonth"].dt.year) * 12 +
    (df["InvoiceMonth"].dt.month - df["CohortMonth"].dt.month)
)

# Group by CohortMonth & CohortIndex
cohort_data = df.groupby(["CohortMonth", "CohortIndex"])["Customer ID"].nunique()

# Convert to table format
retention_matrix = cohort_data.unstack()

# Calculate retention rate
cohort_size = retention_matrix[0]
retention_rate = retention_matrix.divide(cohort_size, axis=0)

print(retention_rate.head())

import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(12,8))
sns.heatmap(retention_rate, annot=False, cmap="Blues")
plt.title("Customer Retention Cohort Analysis")
plt.ylabel("Cohort Month")
plt.xlabel("Months Since First Purchase")
plt.show()
# Calculate churn rate
churn_rate = 1 - retention_rate

print(churn_rate.head())
# Create Revenue column
df["Revenue"] = df["Quantity"] * df["Price"]

# Revenue per customer
customer_revenue = df.groupby("Customer ID")["Revenue"].sum()

# Average CLV
average_clv = customer_revenue.mean()

print("Average CLV:", round(average_clv, 2))
# Get max CohortIndex per customer
customer_activity = df.groupby("Customer ID")["CohortIndex"].max().reset_index()

# If customer only purchased in Month 0 → churned
customer_activity["Churned"] = customer_activity["CohortIndex"] == 0

print(customer_activity.head())
# Feature engineering
features = df.groupby("Customer ID").agg({
    "Revenue": "sum",
    "Invoice": "nunique",
    "Quantity": "sum"
}).reset_index()

features.columns = ["Customer ID", "TotalRevenue", "TotalOrders", "TotalQuantity"]

# Merge churn label
ml_data = features.merge(customer_activity[["Customer ID", "Churned"]], on="Customer ID")

print(ml_data.head())
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

X = ml_data[["TotalRevenue", "TotalOrders", "TotalQuantity"]]
y = ml_data["Churned"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print(classification_report(y_test, predictions))
import datetime as dt

snapshot_date = df["InvoiceDate"].max() + dt.timedelta(days=1)

rfm = df.groupby("Customer ID").agg({
    "InvoiceDate": lambda x: (snapshot_date - x.max()).days,
    "Invoice": "nunique",
    "Revenue": "sum"
})

rfm.columns = ["Recency", "Frequency", "Monetary"]

print(rfm.head())
rfm["Segment"] = "Low"

rfm.loc[(rfm["Monetary"] > rfm["Monetary"].quantile(0.75)), "Segment"] = "High Value"

print(rfm["Segment"].value_counts())
total_revenue = df["Revenue"].sum()
total_customers = df["Customer ID"].nunique()
avg_order_value = df["Revenue"].sum() / df["Invoice"].nunique()
repeat_rate = 1 - customer_activity["Churned"].mean()

print("Total Revenue:", round(total_revenue,2))
print("Total Customers:", total_customers)
print("Average Order Value:", round(avg_order_value,2))
print("Repeat Rate:", round(repeat_rate,2))
from xgboost import XGBClassifier
from sklearn.metrics import classification_report

model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print(classification_report(y_test, predictions))
import matplotlib.pyplot as plt

importance = model.feature_importances_
features_list = X.columns

plt.barh(features_list, importance)
plt.title("Feature Importance - Churn Model")
plt.show()
avg_retention = retention_rate.mean()
avg_retention.plot()
plt.title("Average Retention Decay Curve")
plt.xlabel("Months Since First Purchase")
plt.ylabel("Retention Rate")
plt.show()
customer_revenue = df.groupby("Customer ID")["Revenue"].sum().sort_values(ascending=False)

top_20_percent = int(len(customer_revenue) * 0.2)
revenue_share = customer_revenue.head(top_20_percent).sum() / customer_revenue.sum()

print("Top 20% Revenue Share:", round(revenue_share,2))