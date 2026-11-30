
# Program 6: Logistic Regression

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import ConfusionMatrixDisplay

# Load dataset
df = pd.read_csv("data.csv", sep=";")

# Separate features and target
X = df.drop("Target", axis=1)
y = df["Target"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create Logistic Regression model
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

# Train model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("LOGISTIC REGRESSION RESULTS")
print("\nAccuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Predict a new student sample
new_student = X_test.iloc[[0]]
prediction = model.predict(new_student)

print("\nNew Student Prediction:")
print(prediction[0])

# Display confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred,
    labels=model.classes_,
    display_labels=model.classes_,
    cmap="Blues"
)

plt.title("Logistic Regression Confusion Matrix")
plt.tight_layout()
plt.savefig("logistic_regression.png")
plt.show()

print("\nLogistic Regression Completed Successfully!")