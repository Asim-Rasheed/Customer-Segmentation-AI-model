import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv('customers.csv')

# Features used for clustering
features = ['Age', 'AnnualIncome', 'SpendingScore']
X = df[features]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train KMeans
kmeans = KMeans(n_clusters=5, random_state=42)
kmeans.fit(X_scaled)

# Assign cluster labels
df['Cluster'] = kmeans.labels_

# Print the first 5 customers
print(df.head())
# Human-readable labels for clusters
cluster_names = {
    0: "Young High Spenders",
    1: "Budget-Conscious Customers",
    2: "Average Spenders",
    3: "Older Low Spenders",
    4: "Mid-age Loyal Customers"
}

# --- Predict function ---
def predict_new_customer():
    print("\nEnter new customer details to predict their segment:")
    try:
        age = int(input("Age (20-65): "))
        income = float(input("Annual Income (e.g. 45000): "))
        spending = int(input("Spending Score (1-100): "))

        new_customer = pd.DataFrame([[age, income, spending]], columns=features)
        new_scaled = scaler.transform(new_customer)
        cluster = kmeans.predict(new_scaled)[0]

        print(f"\n🟢 The customer belongs to cluster #{cluster} → {cluster_names.get(cluster, 'Unknown Group')}.\n")


    except Exception as e:
        print("❌ Error:", e)
        print("Please enter valid numeric inputs.")

# --- THIS MUST BE PRESENT TO RUN INPUT ---
predict_new_customer()


