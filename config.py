"""Configuration settings and validation bounds for Agricultural Decision Support System.

Academic Project: Crop and Fertilizer Recommendation Using Hidden Naive Bayes
Author / Role: Senior ML Engineer & Academic Mentor
"""

import os
import secrets

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model", "saved_models")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Secret key: loaded from environment or securely generated
SECRET_KEY = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(24)

# Realistic agronomic and physical feature boundary constraints
FEATURE_RANGES = {
    "n": {"min": 0.0, "max": 200.0, "label": "Nitrogen (N)", "unit": "kg/ha"},
    "p": {"min": 0.0, "max": 200.0, "label": "Phosphorus (P)", "unit": "kg/ha"},
    "k": {"min": 0.0, "max": 300.0, "label": "Potassium (K)", "unit": "kg/ha"},
    "temperature": {"min": 0.0, "max": 60.0, "label": "Temperature", "unit": "°C"},
    "humidity": {"min": 0.0, "max": 100.0, "label": "Relative Humidity", "unit": "%"},
    "ph": {"min": 2.0, "max": 12.0, "label": "Soil pH", "unit": "pH scale"},
    "rainfall": {"min": 0.0, "max": 1000.0, "label": "Rainfall", "unit": "mm"},
    "moisture": {"min": 0.0, "max": 100.0, "label": "Soil Moisture", "unit": "%"}
}

# Categories present in training datasets
SUPPORTED_SOIL_TYPES = ["Black", "Clayey", "Loamy", "Red", "Sandy"]

SUPPORTED_FERTILIZER_CROPS = [
    "Barley",
    "Cotton",
    "Ground Nuts",
    "Maize",
    "Millets",
    "Oil seeds",
    "Paddy",
    "Pulses",
    "Sugarcane",
    "Tobacco",
    "Wheat"
]

# Agronomically verified crop mapping between Crop dataset and Fertilizer dataset
CROP_TO_FERTILIZER_MAPPING = {
    "rice": "Paddy",
    "maize": "Maize",
    "cotton": "Cotton",
    "chickpea": "Pulses",
    "kidneybeans": "Pulses",
    "pigeonpeas": "Pulses",
    "mothbeans": "Pulses",
    "mungbean": "Pulses",
    "blackgram": "Pulses",
    "lentil": "Pulses",
    # Unmapped crops (explicitly mapped to None to prevent fabrication)
    "apple": None,
    "banana": None,
    "coconut": None,
    "coffee": None,
    "grapes": None,
    "jute": None,
    "mango": None,
    "muskmelon": None,
    "orange": None,
    "papaya": None,
    "pomegranate": None,
    "watermelon": None
}

AGRONOMIC_DISCLAIMER = (
    "Academic Notice & Agronomic Disclaimer: Recommendations provided by this system "
    "are statistical inferences produced by a mathematical Hidden Naive Bayes (HNB) model "
    "trained on historical agro-climatic datasets. No arbitrary nutrient deficiency tags "
    "or chemical fertilizer dosages are fabricated. Chemical fertilizer application rates "
    "must be verified via local soil testing laboratory (STL) protocols and certified agronomist guidance."
)
