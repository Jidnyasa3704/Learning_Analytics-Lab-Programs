
# Program 7: Decision Tree Classification

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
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

# Create Decision Tree model
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
print("DECISION TREE RESULTS")
print("\nAccuracy:", accuracy_score(y_test, y_pred) * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Classify a new student sample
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

plt.title("Decision Tree Confusion Matrix")
plt.tight_layout()
plt.savefig("decision_tree_matrix.png")
plt.show()

# Visualize decision tree
plt.figure(figsize=(20, 10))

plot_tree(
    model,
    feature_names=X.columns,
    class_names=model.classes_,
    filled=True,
    rounded=True,
    fontsize=7
)

plt.title("Decision Tree Classification")
plt.savefig("decision_tree.png")
plt.show()

print("\nDecision Tree Completed Successfully!")
