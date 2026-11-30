
# Program 4: Data Visualization Techniques

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data.csv", sep=";")

# Create visualization area
plt.figure(figsize=(12, 10))

# 1. Bar Chart
plt.subplot(2, 2, 1)
sns.countplot(data=df, x="Target")
plt.title("Student Outcome Distribution")
plt.xlabel("Student Outcome")
plt.ylabel("Number of Students")

# 2. Histogram
plt.subplot(2, 2, 2)
plt.hist(df["Age at enrollment"], bins=15)
plt.title("Student Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")

# 3. Scatter Plot
plt.subplot(2, 2, 3)
plt.scatter(
    df["Curricular units 1st sem (grade)"],
    df["Curricular units 2nd sem (grade)"],
    alpha=0.5
)
plt.title("First Semester vs Second Semester Grades")
plt.xlabel("First Semester Grade")
plt.ylabel("Second Semester Grade")

# 4. Heatmap
plt.subplot(2, 2, 4)
sns.heatmap(
    df[[
        "Age at enrollment",
        "Admission grade",
        "Curricular units 1st sem (grade)",
        "Curricular units 2nd sem (grade)",
        "GDP"
    ]].corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Heatmap")

# Adjust layout
plt.tight_layout()

# Save visualization
plt.savefig("visualization.png")

# Display graphs
plt.show()

print("Data Visualization Completed Successfully!")