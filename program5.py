
# Program 5: Simple and Multiple Linear Regression

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("data.csv", sep=";")

# Remove records with zero semester grades
df = df[
    (df["Curricular units 1st sem (grade)"] > 0) &
    (df["Curricular units 2nd sem (grade)"] > 0)
]

# Target variable
y = df["Curricular units 2nd sem (grade)"]

# --------------------------------
# 1. Simple Linear Regression
# --------------------------------

X_simple = df[["Curricular units 1st sem (grade)"]]

X_train, X_test, y_train, y_test = train_test_split(
    X_simple, y, test_size=0.2, random_state=42
)

simple_model = LinearRegression()
simple_model.fit(X_train, y_train)

simple_pred = simple_model.predict(X_test)

print("SIMPLE LINEAR REGRESSION")
print("Predicted Grades:", simple_pred[:5])
print("Mean Absolute Error:", mean_absolute_error(y_test, simple_pred))
print("R2 Score:", r2_score(y_test, simple_pred))

# Plot simple regression
plt.figure(figsize=(7, 5))
plt.scatter(X_test, y_test, label="Actual Grades")
plt.scatter(X_test, simple_pred, label="Predicted Grades")
plt.xlabel("First Semester Grade")
plt.ylabel("Second Semester Grade")
plt.title("Simple Linear Regression")
plt.legend()
plt.savefig("simple_regression.png")
plt.show()

# --------------------------------
# 2. Multiple Linear Regression
# --------------------------------

X_multiple = df[
    [
        "Curricular units 1st sem (grade)",
        "Admission grade",
        "Age at enrollment"
    ]
]

X_train, X_test, y_train, y_test = train_test_split(
    X_multiple, y, test_size=0.2, random_state=42
)

multiple_model = LinearRegression()
multiple_model.fit(X_train, y_train)

multiple_pred = multiple_model.predict(X_test)

print("\nMULTIPLE LINEAR REGRESSION")
print("Predicted Grades:", multiple_pred[:5])
print("Mean Absolute Error:", mean_absolute_error(y_test, multiple_pred))
print("R2 Score:", r2_score(y_test, multiple_pred))

# Plot multiple regression predictions
plt.figure(figsize=(7, 5))
plt.scatter(y_test, multiple_pred)
plt.xlabel("Actual Grades")
plt.ylabel("Predicted Grades")
plt.title("Multiple Linear Regression")
plt.savefig("multiple_regression.png")
plt.show()

print("\nLinear Regression Completed Successfully!")