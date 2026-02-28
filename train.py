import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

# Load dataset
data = pd.read_csv("data/insurance.csv")

print("Dataset Loaded Successfully")
print("Shape:", data.shape)

# Show first few rows
print(data.head())

# Check target column name
print("Columns:", data.columns)

# IMPORTANT:
# For this dataset, target column is usually named 'FraudFound_P' or similar.
# We will adjust after checking column names.

# Change this if needed after you run once
target_column = "FraudFound_P"

# Split features and target
X = data.drop(target_column, axis=1)
y = data[target_column]

# Encode categorical columns
le = LabelEncoder()
for col in X.select_dtypes(include='object').columns:
    X[col] = le.fit_transform(X[col])

# Handle imbalance using SMOTE
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X, y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(class_weight='balanced')
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(model, "model/fraud_model.pkl")

print("\nModel saved successfully in model folder.")