
# Program 10: Artificial Neural Network with Backpropagation

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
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

# Create ANN model
model = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        solver="adam",
        max_iter=500,
        random_state=42
    )
)

# Train ANN model using backpropagation
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("ARTIFICIAL NEURAL NETWORK RESULTS")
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

plt.title("ANN Confusion Matrix")
plt.tight_layout()
plt.savefig("ann_confusion_matrix.png")
plt.show()

# Plot training loss
ann_model = model.named_steps["mlpclassifier"]

plt.figure(figsize=(8, 5))
plt.plot(ann_model.loss_curve_)
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("ANN Training Loss Curve")
plt.grid()
plt.tight_layout()
plt.savefig("ann_loss_curve.png")
plt.show()

print("\nANN with Backpropagation Completed Successfully!")