import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

image_folder = r"C:\Users\Daama\Desktop\Restaurant-EDA\images"
# ===============================
# Load Dataset
# ===============================
df = pd.read_csv(r"C:\Users\Daama\Desktop\Restaurant-EDA\data\Sales_Data.csv")

print(df.head())
print(df.isnull().sum())

# ===============================
# Data Cleaning
# ===============================
categorical_cols = ['City', 'Product', 'Payment Method', 'Manager']

for col in categorical_cols:
    df[col] = df[col].str.strip()
    df[col] = df[col].str.replace(r'\s+', ' ', regex=True)

df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

# Create Total Sales column
df['Total Sales'] = df['Price'] * df['Quantity']

print(df.info())

# ===============================
# Descriptive Statistics
# ===============================
print(df[['Price', 'Quantity', 'Total Sales']].describe())

print("\nCity Counts")
print(df['City'].value_counts())

print("\nProduct Counts")
print(df['Product'].value_counts())

print("\nPayment Method Counts")
print(df['Payment Method'].value_counts())

# ===============================
# Aggregate Calculations
# ===============================
city_sales = df.groupby('City')['Total Sales'].sum().sort_values(ascending=False)

product_sales = df.groupby('Product')['Total Sales'].sum().sort_values(ascending=False)

payment_sales = df.groupby('Payment Method')['Total Sales'].sum()

manager_sales = df.groupby('Manager')['Total Sales'].sum().sort_values(ascending=False)

date_sales = df.groupby('Date')['Total Sales'].sum()

# ===============================
# KPI Metrics
# ===============================
total_revenue = df['Total Sales'].sum()
total_orders = len(df)
avg_order_value = df['Total Sales'].mean()
total_quantity = df['Quantity'].sum()

print("\nTotal Revenue:", total_revenue)
print("Total Orders:", total_orders)
print("Average Order Value:", avg_order_value)
print("Total Quantity Sold:", total_quantity)

# ===============================
# Top Performers
# ===============================
print("\nTop Cities")
print(city_sales)

print("\nTop Products")
print(product_sales)

print("\nManager Performance")
print(manager_sales)

# ===============================
# Sales by City
# ===============================
plt.figure(figsize=(8,5))
sns.barplot(x=city_sales.index, y=city_sales.values)
plt.title('Total Sales by City')
plt.xlabel('City')
plt.ylabel('Total Sales')
plt.tight_layout()

plt.savefig(os.path.join(image_folder, "sales_by_city.png"),
            dpi=300,
            bbox_inches='tight')

plt.show()

# ===============================
# Sales by Product
# ===============================
plt.figure(figsize=(8,5))
sns.barplot(x=product_sales.index, y=product_sales.values)
plt.title('Total Sales by Product')
plt.xlabel('Product')
plt.ylabel('Total Sales')
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(os.path.join(image_folder, "sales_by_product.png"),
            dpi=300,
            bbox_inches='tight')

plt.show()

# ===============================
# Payment Method Distribution
# ===============================
plt.figure(figsize=(6,6))
plt.pie(payment_sales,
        labels=payment_sales.index,
        autopct='%1.1f%%')
plt.title('Sales by Payment Method')

plt.savefig(os.path.join(image_folder, "payment_method_distribution.png"),
            dpi=300,
            bbox_inches='tight')

plt.show()

# ===============================
# Manager Performance
# ===============================
plt.figure(figsize=(8,5))
sns.barplot(x=manager_sales.index, y=manager_sales.values)
plt.title('Total Sales by Manager')
plt.xlabel('Manager')
plt.ylabel('Total Sales')
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(os.path.join(image_folder, "manager_performance.png"),
            dpi=300,
            bbox_inches='tight')

plt.show()

# ===============================
# Daily Sales Trend
# ===============================
plt.figure(figsize=(10,5))
sns.lineplot(x=date_sales.index, y=date_sales.values)
plt.title('Sales Trend Over Time')
plt.xlabel('Date')
plt.ylabel('Total Sales')
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(os.path.join(image_folder, "daily_sales_trend.png"),
            dpi=300,
            bbox_inches='tight')

plt.show()

# ===============================
# Monthly Sales
# ===============================
df['Month'] = df['Date'].dt.month_name()

monthly_sales = (
    df.groupby('Month')['Total Sales']
    .sum()
    .reindex([
        'January', 'February', 'March', 'April',
        'May', 'June', 'July', 'August',
        'September', 'October', 'November', 'December'
    ])
)

plt.figure(figsize=(10, 5))
sns.barplot(
    x=monthly_sales.index,
    y=monthly_sales.values
)

plt.title("Monthly Sales")
plt.xlabel("Month")
plt.ylabel("Total Sales")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    os.path.join(image_folder, "monthly_sales.png"),
    dpi=300,
    bbox_inches='tight'
)

plt.show()
# ===============================
# Correlation Matrix
# ===============================
corr = df[['Price', 'Quantity', 'Total Sales']].corr()

plt.figure(figsize=(5,4))
sns.heatmap(corr,
            annot=True,
            cmap='coolwarm')
plt.title("Correlation Matrix")

plt.savefig(os.path.join(image_folder, "correlation_matrix.png"),
            dpi=300,
            bbox_inches='tight')

plt.show()

# ===============================
# Outlier Detection
# ===============================
plt.figure(figsize=(6,4))
sns.boxplot(y=df['Total Sales'])
plt.title("Outliers in Total Sales")

plt.savefig(os.path.join(image_folder, "outliers_total_sales.png"),
            dpi=300,
            bbox_inches='tight')

plt.show()

# ===============================
# Product Sales Across Cities
# ===============================
pivot_table = pd.pivot_table(
    df,
    values='Total Sales',
    index='City',
    columns='Product',
    aggfunc='sum'
)

plt.figure(figsize=(10,6))
sns.heatmap(pivot_table,
            annot=True,
            cmap='YlGnBu')
plt.title("Product Sales Across Cities")

plt.savefig(os.path.join(image_folder, "product_sales_across_cities.png"),
            dpi=300,
            bbox_inches='tight')

plt.show()

# ===============================
# Manager Performance by Product
# ===============================
manager_product = pd.pivot_table(
    df,
    values='Total Sales',
    index='Manager',
    columns='Product',
    aggfunc='sum'
)

plt.figure(figsize=(10,6))
sns.heatmap(manager_product,
            annot=True,
            cmap='Blues')
plt.title("Manager Performance by Product")

plt.savefig(os.path.join(image_folder, "manager_performance_by_product.png"),
            dpi=300,
            bbox_inches='tight')

plt.show()

# ===============================
# Distribution of Total Sales
# ===============================
plt.figure(figsize=(7,5))
sns.histplot(df['Total Sales'],
             bins=20,
             kde=True)

plt.title('Distribution of Total Sales')

plt.savefig(os.path.join(image_folder, "distribution_of_total_sales.png"),
            dpi=300,
            bbox_inches='tight')

plt.show()

# ===============================
# Top 10 Orders
# ===============================
top_orders = (
    df.sort_values(
        by='Total Sales',
        ascending=False
    )
    .head(10)
)

print("\nTop 10 Orders")
print(top_orders)