import random
import pandas as pd

data = []

for i in range(5000):

    rainfall = random.uniform(0, 200)
    soil_moisture = random.uniform(0, 100)
    slope = random.uniform(5, 50)
    elevation = random.uniform(100, 2500)
    historical_landslide = random.choice([0, 1])

    score = (
        rainfall * 0.35
        + soil_moisture * 0.30
        + slope * 0.20
        + historical_landslide * 15
    )

    if score < 35:
        risk = 0
    elif score < 60:
        risk = 1
    elif score < 85:
        risk = 2
    else:
        risk = 3

    data.append([
        rainfall,
        soil_moisture,
        slope,
        elevation,
        historical_landslide,
        risk
    ])

df = pd.DataFrame(data, columns=[
    "rainfall",
    "soil_moisture",
    "slope",
    "elevation",
    "historical_landslide",
    "risk"
])

df.to_csv("landslide_dataset.csv", index=False)

print("Dataset generated successfully!")
print("Rows:", len(df))
print()
print(df.head())
print()
print("Risk distribution:")
print(df["risk"].value_counts().sort_index())