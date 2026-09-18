from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
from datetime import datetime

app = FastAPI()


# ==============================
# CORS
# ==============================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================
# LOAD ML MODEL
# ==============================

model = joblib.load("landslide_model.pkl")


# ==============================
# SENSOR DATA MODEL
# ==============================

class SensorData(BaseModel):

    rain: int
    soil: int

    rain_percent: int
    soil_percent: int

    risk_score: int
    status: str


# ==============================
# LATEST DATA
# ==============================

latest_data = {}


# ==============================
# HOME
# ==============================

@app.get("/")
def home():

    return {
        "message": "NER-SAFE Landslide Monitoring Backend is Running!"
    }


# ==============================
# RECEIVE SENSOR DATA
# ==============================

@app.post("/sensor-data")
def receive_sensor_data(data: SensorData):

    global latest_data


    # --------------------------
    # Convert sensor values
    # --------------------------

    rainfall = data.rain_percent * 0.5

    soil_moisture = data.soil_percent


    # --------------------------
    # Prototype terrain features
    # --------------------------

    slope = 35

    elevation = 1000

    historical_landslide = 1


    # --------------------------
    # ML INPUT
    # --------------------------

    sample = pd.DataFrame([
        {
            "rainfall": rainfall,
            "soil_moisture": soil_moisture,
            "slope": slope,
            "elevation": elevation,
            "historical_landslide": historical_landslide
        }
    ])


    # --------------------------
    # ML PREDICTION
    # --------------------------

    prediction = model.predict(sample)[0]
    

    probabilities = model.predict_proba(sample)[0]

    confidence = round(
        max(probabilities) * 100,
        2
    )


    # --------------------------
    # RISK LABELS
    # --------------------------

    labels = {

        0: "SAFE",

        1: "MODERATE",

        2: "HIGH",

        3: "CRITICAL"
    }


    ml_status = labels[int(prediction)]
    
    # ==========================================
    # ROAD CONNECTIVITY + EMERGENCY PRIORITY
    # ==========================================

    if ml_status == "CRITICAL":
        road_status = "BLOCKED"
        emergency_priority = "P1"

    elif ml_status == "HIGH":
        road_status = "AT RISK"
        emergency_priority = "P1"

    elif ml_status == "MODERATE":
        road_status = "OPEN - MONITORING"
        emergency_priority = "P2"

    else:
        road_status = "OPEN"
        emergency_priority = "P3"


    # --------------------------
    # LIVE TIMESTAMP
    # --------------------------

    last_seen = datetime.now().isoformat()


    # --------------------------
    # STORE LATEST DATA
    # --------------------------

    latest_data = {

        "rain": data.rain,

        "soil": data.soil,

        "rain_percent": data.rain_percent,

        "soil_percent": data.soil_percent,

        "ml_risk": int(prediction),

        "ml_status": ml_status,

        "ml_confidence": confidence,
        
        "road_status":road_status,
        "emergency_priority":emergency_priority,

        "slope": slope,

        "elevation": elevation,

        "historical_landslide": historical_landslide,

        "last_seen": last_seen
    }


    # --------------------------
    # TERMINAL LOG
    # --------------------------

    print()

    print("================================")

    print("       LIVE ML PREDICTION")

    print("================================")

    print(
        "Rain:",
        data.rain_percent,
        "%"
    )

    print(
        "Soil:",
        data.soil_percent,
        "%"
    )

    print(
        "ML Risk:",
        ml_status
    )

    print(
        "Confidence:",
        confidence,
        "%"
    )

    print(
        "Last Seen:",
        last_seen
    )

    print("================================")


    return {

        "message":
        "Sensor data processed by ML",

        "data":
        latest_data
    }


# ==============================
# LATEST DATA
# ==============================

@app.get("/latest")
def latest():

    return latest_data