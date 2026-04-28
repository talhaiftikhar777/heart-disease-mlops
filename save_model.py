# save_model.py
# Trains model and saves it as a .pkl file
# Run this ONCE before building Docker

import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Load data
df = pd.read_csv("data/heart_cleveland_upload.csv")
X  = df.drop("condition", axis=1)
y  = df["condition"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Scaler
scaler = StandardScaler()
scaler.fit(X_train)

# Save
os.makedirs("models", exist_ok=True)

with open("models/heart_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("✅ heart_model.pkl saved")
print("✅ scaler.pkl saved")