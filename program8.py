
# Program 8: Naive Bayes Classification

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import ConfusionMatrixDisplay

# Load dataset
df = pd.read_csv("data.csv", sep=";")

# Separate input and output
X = df.drop("Target", axis=1)
y = df["Target"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create Naive Bayes model
model = GaussianNB()

# Train model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
print("NAIVE BAYES RESULTS")

accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy * 100, "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Predict a new student sample
new_student = X_test.iloc[[0]]
prediction = model.predict(new_student)

print("\nNew Student Prediction:")
print(prediction[0])

# Confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred,
    labels=model.classes_,
    display_labels=model.classes_,
    cmap="Blues"
)

plt.title("Naive Bayes Confusion Matrix")
plt.tight_layout()
plt.savefig("naive_bayes.png")
plt.show()

print("\nNaive Bayes Completed Successfully!")