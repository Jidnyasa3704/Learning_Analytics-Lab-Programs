
# Program 1: Import and Export Data using Pandas

import pandas as pd

# Import dataset
df = pd.read_csv("data.csv", sep=";")

# Display first five records
print("First Five Records:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
print(df.info())

# Export data into a new CSV file
df.to_csv("student_data_export.csv", index=False)

print("\nData exported successfully!")