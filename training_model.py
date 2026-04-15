# ================== IMPORTS ==================
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error

# ================== LOAD DATA ==================
df = pd.read_csv("smart_agriculture_10000.csv")

print("Dataset Loaded:", df.shape)

# ================== PREPROCESSING ==================

# Encode categorical columns
le_crop = LabelEncoder()
le_soil = LabelEncoder()
le_fert = LabelEncoder()

df["crop_type"] = le_crop.fit_transform(df["crop_type"])
df["soil_type"] = le_soil.fit_transform(df["soil_type"])
df["fertilizer"] = le_fert.fit_transform(df["fertilizer"])

# Convert labels
df["irrigation_needed"] = df["irrigation_needed"].map({"YES":1,"NO":0})
df["anomaly"] = df["anomaly"].map({"Normal":0,"Fault":1})

# ================== FEATURES ==================
features = [
    "soil_moisture",
    "temperature",
    "humidity",
    "crop_type",
    "soil_type",
    "rainfall"
]

X = df[features]

# ================== TRAIN TEST SPLIT ==================
X_train, X_test, y_train_irrigation, y_test_irrigation = train_test_split(
    X, df["irrigation_needed"], test_size=0.2, random_state=42
)

# ================== MODEL 1: IRRIGATION ==================
print("\nTraining Irrigation Model...")

model_irrigation = RandomForestClassifier(n_estimators=100)
model_irrigation.fit(X_train, y_train_irrigation)

y_pred_irr = model_irrigation.predict(X_test)

print("Irrigation Accuracy:", accuracy_score(y_test_irrigation, y_pred_irr))
print(classification_report(y_test_irrigation, y_pred_irr))

# ================== MODEL 2: IRRIGATION TIME ==================
print("\nTraining Duration Model...")

y_train_time = df.loc[X_train.index, "irrigation_duration"]
y_test_time = df.loc[X_test.index, "irrigation_duration"]

model_time = RandomForestRegressor(n_estimators=100)
model_time.fit(X_train, y_train_time)

y_pred_time = model_time.predict(X_test)

print("Duration MAE:", mean_absolute_error(y_test_time, y_pred_time))

# ================== MODEL 3: FERTILIZER ==================
print("\nTraining Fertilizer Model...")

y_train_fert = df.loc[X_train.index, "fertilizer"]
y_test_fert = df.loc[X_test.index, "fertilizer"]

model_fert = DecisionTreeClassifier()
model_fert.fit(X_train, y_train_fert)

y_pred_fert = model_fert.predict(X_test)

print("Fertilizer Accuracy:", accuracy_score(y_test_fert, y_pred_fert))

# ================== SAVE MODELS ==================
print("\nSaving Models...")

joblib.dump(model_irrigation, "irrigation_model.pkl")
joblib.dump(model_time, "time_model.pkl")
joblib.dump(model_fert, "fert_model.pkl")

joblib.dump(le_crop, "le_crop.pkl")
joblib.dump(le_soil, "le_soil.pkl")
joblib.dump(le_fert, "le_fert.pkl")

print("✅ All models saved successfully!")