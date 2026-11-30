
# Program 2: Data Pre-processing Techniques

import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Load dataset
df = pd.read_csv("data.csv", sep=";")

print("Original Dataset Shape:", df.shape)

# 1. Check missing values
print("\nMissing Values:")
print(df.isnull().sum().sum())

# 2. Remove duplicate records
df = df.drop_duplicates()

# 3. Handle missing values
for col in df.columns:
    if df[col].isnull().any():
        if df[col].dtype == "object":
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].median())

# 4. Encode target column
le = LabelEncoder()
df["Target"] = le.fit_transform(df["Target"])

print("\nEncoded Target Values:")
print(dict(zip(le.classes_, le.transform(le.classes_))))

# 5. Feature Scaling
X = df.drop("Target", axis=1)
y = df["Target"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Convert scaled data into DataFrame
scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
scaled_df["Target"] = y.values

# 6. Export processed dataset
scaled_df.to_csv("preprocessed_data.csv", index=False)

print("\nPreprocessing Completed Successfully!")
print("Final Dataset Shape:", scaled_df.shape)
print("\nFirst Five Processed Records:")
print(scaled_df.head())