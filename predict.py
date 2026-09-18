import joblib
import pandas as pd

# Load trained model
model = joblib.load("landslide_model.pkl")

# Sample live-like sensor data
sample = pd.DataFrame([{
    "rainfall": 114,
    "soil_moisture": 0,
    "slope": 35,
    "elevation": 1000,
    "historical_landslide": 1
}])

# Predict
prediction = model.predict(sample)[0]
probabilities = model.predict_proba(sample)[0]

labels = {
    0: "SAFE",
    1: "MODERATE",
    2: "HIGH",
    3: "CRITICAL"
}

print("==============================")
print(" LANDSLIDE ML PREDICTION")
print("==============================")

print("Predicted Risk:", labels[prediction])
print("Confidence:", round(max(probabilities) * 100, 2), "%")