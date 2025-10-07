import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv("customers.csv")

# Prepare features
features = ['Age', 'AnnualIncome', 'SpendingScore']
X = df[features]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train KMeans model
kmeans = KMeans(n_clusters=5, random_state=42)
kmeans.fit(X_scaled)
df['Cluster'] = kmeans.labels_

# Cluster labels
cluster_names = {
    0: "Young High Spenders",
    1: "Budget-Conscious Customers",
    2: "Average Spenders",
    3: "Older Low Spenders",
    4: "Mid-age Loyal Customers"
}

# Streamlit UI
st.title("🧠 Customer Segmentation App")

st.markdown("Enter new customer details to predict their segment:")

age = st.slider("Age", 20, 65, 30)
income = st.number_input("Annual Income ($)", min_value=15000, max_value=120000, value=45000)
spending = st.slider("Spending Score (1-100)", 1, 100, 50)

if st.button("Predict Cluster"):
    new_customer = pd.DataFrame([[age, income, spending]], columns=features)
    new_scaled = scaler.transform(new_customer)
    cluster = kmeans.predict(new_scaled)[0]
    label = cluster_names.get(cluster, "Unknown")
    st.success(f"🟢 This customer belongs to Cluster #{cluster}: **{label}**")

st.subheader("📊 Sample of Segmented Customers")
st.dataframe(df[['CustomerID', 'Age', 'AnnualIncome', 'SpendingScore', 'Cluster']].head())
# --- 2D Cluster Visualization ---
st.subheader("📍 Customer Segmentation Visualization")

fig, ax = plt.subplots(figsize=(8, 6))

for cluster_id in sorted(df['Cluster'].unique()):
    cluster_data = df[df['Cluster'] == cluster_id]
    ax.scatter(cluster_data['AnnualIncome'], cluster_data['SpendingScore'],
               label=f'Cluster {cluster_id}', s=60)

# Plot cluster centers
centers = scaler.inverse_transform(kmeans.cluster_centers_)
ax.scatter(centers[:, 1], centers[:, 2], c='black', s=200, marker='X', label='Centroids')

ax.set_xlabel('Annual Income')
ax.set_ylabel('Spending Score')
ax.set_title('Customer Segments')
ax.legend(title='Cluster')
ax.grid(True)

# Display the plot in Streamlit
st.pyplot(fig)
