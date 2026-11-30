
# Program 12: Boosting Ensemble Method (AdaBoost)

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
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

# Create AdaBoost model
model = AdaBoostClassifier(
    n_estimators=100,
    learning_rate=0.5,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("BOOSTING (ADABOOST) RESULTS")
print("\nAccuracy:", accuracy * 100, "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Predict a new student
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

plt.title("AdaBoost Confusion Matrix")
plt.tight_layout()
plt.savefig("adaboost_confusion_matrix.png")
plt.show()

# Display feature importance
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False).head(10)

plt.figure(figsize=(9, 5))
importance.sort_values().plot(kind="barh")
plt.xlabel("Importance")
plt.title("AdaBoost Feature Importance")
plt.tight_layout()
plt.savefig("adaboost_feature_importance.png")
plt.show()

print("\nAdaBoost Completed Successfully!")
