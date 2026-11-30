
# Program 3: Dimensionality Reduction using PCA

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder

# Load dataset
df = pd.read_csv("data.csv", sep=";")

# Separate input features and target
X = df.drop("Target", axis=1)
y = df["Target"]

# Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Create reduced dataset
pca_df = pd.DataFrame(
    X_pca,
    columns=["Principal Component 1", "Principal Component 2"]
)

# Display explained variance
print("Explained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nTotal Variance Retained:")
print(sum(pca.explained_variance_ratio_) * 100, "%")

print("\nReduced Dataset:")
print(pca_df.head())

# Encode target for visualization
le = LabelEncoder()
colors = le.fit_transform(y)

# Plot PCA results
plt.figure(figsize=(8, 5))
plt.scatter(
    pca_df["Principal Component 1"],
    pca_df["Principal Component 2"],
    c=colors,
    cmap="viridis",
    alpha=0.6
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA - Student Dataset")
plt.colorbar(label="Student Category")
plt.savefig("pca_plot.png")
plt.show()

# Export reduced data
pca_df["Target"] = y.values
pca_df.to_csv("pca_reduced_data.csv", index=False)

print("\nPCA Completed Successfully!")