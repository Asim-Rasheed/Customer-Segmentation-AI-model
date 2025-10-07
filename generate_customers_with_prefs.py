import os
os.chdir(r"C:\Users\Ryzen 5\Desktop\projects\aimodel")
import pandas as pd
import numpy as np

# Seed for reproducibility
np.random.seed(42)

# Number of customers
n_customers = 500

# Define categories
categories = ['Electronics', 'Fashion', 'Groceries', 'Sports', 'Books', 'Home Decor', 'Toys']

# Generate synthetic data
customer_ids = np.arange(1, n_customers + 1)
ages = np.random.randint(20, 66, size=n_customers)
annual_incomes = np.random.normal(45000, 18000, size=n_customers).clip(15000, 120000).astype(int)
spending_scores = np.random.randint(1, 101, size=n_customers)
preferred_categories = np.random.choice(categories, size=n_customers, p=[0.2, 0.2, 0.2, 0.15, 0.1, 0.1, 0.05])

# Create DataFrame
df = pd.DataFrame({
    'CustomerID': customer_ids,
    'Age': ages,
    'AnnualIncome': annual_incomes,
    'SpendingScore': spending_scores,
    'PreferredCategory': preferred_categories
})

# Save to CSV
df.to_csv('customers.csv', index=False)

print("✅ Generated customers.csv with 500 customers including purchase preferences.")
