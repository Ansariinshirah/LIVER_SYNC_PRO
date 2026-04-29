import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

# 1. Load Data (Specifying no header)
file_path = 'data/liver_data.csv'
column_names = [
    'Age', 'Gender', 'Total_Bilirubin', 'Direct_Bilirubin', 
    'Alkaline_Phosphotase', 'Alamine_Aminotransferase', 
    'Aspartate_Aminotransferase', 'Total_Protiens', 
    'Albumin', 'Albumin_and_Globulin_Ratio', 'Dataset'
]

df = pd.read_csv(file_path, names=column_names)

# 2. Preprocessing
# Fill missing values in A/G Ratio if any
df['Albumin_and_Globulin_Ratio'] = df['Albumin_and_Globulin_Ratio'].fillna(df['Albumin_and_Globulin_Ratio'].mean())

# Encode Gender: Female=0, Male=1
le = LabelEncoder()
df['Gender'] = le.fit_transform(df['Gender'])

# 3. Align features with your app's predict_cirrhosis function order:
# app.py order: [tb, db, ap, alt, ast, tp, alb, agr, age, gender]
feature_order = [
    'Total_Bilirubin', 'Direct_Bilirubin', 'Alkaline_Phosphotase', 
    'Alamine_Aminotransferase', 'Aspartate_Aminotransferase', 
    'Total_Protiens', 'Albumin', 'Albumin_and_Globulin_Ratio', 
    'Age', 'Gender'
]

X = df[feature_order]
y = df['Dataset']

# 4. Train Model
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_scaled, y)

# 5. Save Everything in the 'model' folder
if not os.path.exists('model'):
    os.makedirs('model')

joblib.dump(model, 'model/liver_cirrhosis_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')
joblib.dump(le, 'model/label_encoder.pkl')

print("✅ Model, Scaler, and Encoder saved successfully in /model folder!")