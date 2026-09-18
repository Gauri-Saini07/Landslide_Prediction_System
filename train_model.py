import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ==============================
# LOAD DATASET
# ==============================

df = pd.read_csv("landslide_dataset.csv")


# ==============================
# FEATURES
# ==============================

X = df[
    [
        "rainfall",
        "soil_moisture",
        "slope",
        "elevation",
        "historical_landslide"
    ]
]

y = df["risk"]


# ==============================
# TRAIN / TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==============================
# RANDOM FOREST MODEL
# ==============================

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)


print("Training ML model...")

model.fit(X_train, y_train)


# ==============================
# PREDICTION
# ==============================

y_pred = model.predict(X_test)


# ==============================
# ACCURACY
# ==============================

accuracy = accuracy_score(
    y_test,
    y_pred
)


print()
print("================================")
print("     LANDSLIDE ML MODEL")
print("================================")

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)


# ==============================
# CLASSIFICATION REPORT
# ==============================

print()
print("Classification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "SAFE",
            "MODERATE",
            "HIGH",
            "CRITICAL"
        ]
    )
)


# ==============================
# CONFUSION MATRIX
# ==============================

cm = confusion_matrix(
    y_test,
    y_pred
)


print()
print("Confusion Matrix:")

print(cm)


# ==============================
# DRAW CONFUSION MATRIX
# ==============================

plt.figure(figsize=(7, 6))

plt.imshow(cm)

plt.title(
    "Landslide Risk Prediction - Confusion Matrix"
)

plt.xlabel(
    "Predicted Risk"
)

plt.ylabel(
    "Actual Risk"
)


plt.xticks(
    [0, 1, 2, 3],
    [
        "SAFE",
        "MODERATE",
        "HIGH",
        "CRITICAL"
    ]
)

plt.yticks(
    [0, 1, 2, 3],
    [
        "SAFE",
        "MODERATE",
        "HIGH",
        "CRITICAL"
    ]
)


# Add numbers inside matrix

for i in range(4):

    for j in range(4):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )


plt.tight_layout()


# Save image

plt.savefig(
    "confusion_matrix.png",
    dpi=300
)


plt.show()


# ==============================
# SAVE MODEL
# ==============================

joblib.dump(
    model,
    "landslide_model.pkl"
)


print()
print("Model saved as: landslide_model.pkl")

print()
print("Confusion matrix saved as: confusion_matrix.png")