
# Program 13: K-Means Clustering Algorithm

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Load dataset
df = pd.read_csv("data.csv", sep=";")

# Separate features
X = df.drop("Target", axis=1)

# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create K-Means model
kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Fit model and predict clusters
clusters = kmeans.fit_predict(X_scaled)

# Add cluster labels
df["Cluster"] = clusters

# Display cluster information
print("K-MEANS CLUSTERING RESULTS")

print("\nNumber of Clusters:", 3)

print("\nCluster Distribution:")
print(df["Cluster"].value_counts().sort_index())

# Compare clusters with actual student outcomes
print("\nCluster vs Student Outcome:")
print(pd.crosstab(df["Cluster"], df["Target"]))

# Reduce dimensions using PCA for visualization
pca = PCA(n_components=2)
reduced_data = pca.fit_transform(X_scaled)

# Save clustered dataset
df.to_csv("kmeans_clustered_data.csv", index=False)

# Plot clusters
plt.figure(figsize=(9, 6))

plt.scatter(
    reduced_data[:, 0],
    reduced_data[:, 1],
    c=clusters,
    cmap="viridis",
    s=20
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("K-Means Clustering of Students")
plt.colorbar(label="Cluster")
plt.tight_layout()

plt.savefig("kmeans_clusters.png")
plt.show()

print("\nK-Means Clustering Completed Successfully!")
