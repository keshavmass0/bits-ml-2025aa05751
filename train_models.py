"""
Machine Learning Classification Models Implementation
Assignment: 6 ML Models with Evaluation Metrics
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, 
    recall_score, f1_score, matthews_corrcoef,
    classification_report, confusion_matrix
)
import joblib
import os

# Create model directory if it doesn't exist
os.makedirs('model', exist_ok=True)

# Load dataset
print("Loading dataset...")
df = pd.read_csv('Fitness_Health_Tracking_Dataset_with_Missing_Values.csv')

# Data Preprocessing
print("\nPreprocessing data...")

# Remove BOM from first column name if present
df.columns = df.columns.str.replace('\ufeff', '')

# Select features (excluding ID, Name, Date, and target variable)
feature_columns = ['Age', 'Gender', 'Height (cm)', 'Weight (kg)', 
                   'Steps_Taken', 'Calories_Burned', 'Hours_Slept', 
                   'Water_Intake (Liters)', 'Active_Minutes', 
                   'Heart_Rate (bpm)', 'Workout_Type', 'Stress_Level (1-10)']

# Target variable
target_column = 'Mood'

# Prepare features and target
X = df[feature_columns].copy()
y = df[target_column].copy()

# Handle missing values
print("Handling missing values...")
# Fill numerical columns with median
numerical_cols = ['Age', 'Height (cm)', 'Weight (kg)', 'Steps_Taken', 
                  'Calories_Burned', 'Hours_Slept', 'Water_Intake (Liters)', 
                  'Active_Minutes', 'Heart_Rate (bpm)', 'Stress_Level (1-10)']
for col in numerical_cols:
    X[col] = pd.to_numeric(X[col], errors='coerce')
    X[col] = X[col].fillna(X[col].median())

# Fill categorical columns with mode
categorical_cols = ['Gender', 'Workout_Type']
for col in categorical_cols:
    mode_value = X[col].mode()[0] if not X[col].mode().empty else 'Unknown'
    X[col] = X[col].fillna(mode_value)

# Encode categorical variables
print("Encoding categorical variables...")
le_gender = LabelEncoder()
X['Gender'] = le_gender.fit_transform(X['Gender'])

le_workout = LabelEncoder()
X['Workout_Type'] = le_workout.fit_transform(X['Workout_Type'])

# Encode target variable
le_target = LabelEncoder()
y_encoded = le_target.fit_transform(y)

# Split data
print("\nSplitting data into train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# Scale features
print("Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save preprocessor components
joblib.dump(scaler, 'model/scaler.pkl')
joblib.dump(le_gender, 'model/label_encoder_gender.pkl')
joblib.dump(le_workout, 'model/label_encoder_workout.pkl')
joblib.dump(le_target, 'model/label_encoder_target.pkl')

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")
print(f"Number of features: {X_train.shape[1]}")
print(f"Number of classes: {len(np.unique(y_encoded))}")
print(f"Classes: {le_target.classes_}")

# Dictionary to store all results
results = {}

# Function to calculate all metrics
def calculate_metrics(y_true, y_pred, y_pred_proba=None):
    """Calculate all required evaluation metrics"""
    metrics = {}
    
    # Accuracy
    metrics['Accuracy'] = accuracy_score(y_true, y_pred)
    
    # AUC Score (one-vs-rest for multi-class)
    if y_pred_proba is not None:
        try:
            metrics['AUC Score'] = roc_auc_score(y_true, y_pred_proba, 
                                                  multi_class='ovr', average='weighted')
        except:
            metrics['AUC Score'] = 0.0
    else:
        metrics['AUC Score'] = 0.0
    
    # Precision (weighted average for multi-class)
    metrics['Precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Recall (weighted average for multi-class)
    metrics['Recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # F1 Score (weighted average for multi-class)
    metrics['F1 Score'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Matthews Correlation Coefficient
    metrics['MCC Score'] = matthews_corrcoef(y_true, y_pred)
    
    return metrics

# Model 1: Logistic Regression
print("\n" + "="*60)
print("1. Training Logistic Regression...")
print("="*60)
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train)
y_pred_lr = lr_model.predict(X_test_scaled)
y_pred_proba_lr = lr_model.predict_proba(X_test_scaled)
results['Logistic Regression'] = calculate_metrics(y_test, y_pred_lr, y_pred_proba_lr)
joblib.dump(lr_model, 'model/logistic_regression.pkl')
print("✓ Logistic Regression trained and saved")

# Model 2: Decision Tree Classifier
print("\n" + "="*60)
print("2. Training Decision Tree Classifier...")
print("="*60)
dt_model = DecisionTreeClassifier(random_state=42, max_depth=10)
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)
y_pred_proba_dt = dt_model.predict_proba(X_test)
results['Decision Tree'] = calculate_metrics(y_test, y_pred_dt, y_pred_proba_dt)
joblib.dump(dt_model, 'model/decision_tree.pkl')
print("✓ Decision Tree trained and saved")

# Model 3: K-Nearest Neighbor Classifier
print("\n" + "="*60)
print("3. Training K-Nearest Neighbor Classifier...")
print("="*60)
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)
y_pred_knn = knn_model.predict(X_test_scaled)
y_pred_proba_knn = knn_model.predict_proba(X_test_scaled)
results['K-Nearest Neighbor'] = calculate_metrics(y_test, y_pred_knn, y_pred_proba_knn)
joblib.dump(knn_model, 'model/knn.pkl')
print("✓ KNN trained and saved")

# Model 4: Naive Bayes Classifier (Gaussian)
print("\n" + "="*60)
print("4. Training Naive Bayes Classifier (Gaussian)...")
print("="*60)
nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)
y_pred_nb = nb_model.predict(X_test_scaled)
y_pred_proba_nb = nb_model.predict_proba(X_test_scaled)
results['Naive Bayes'] = calculate_metrics(y_test, y_pred_nb, y_pred_proba_nb)
joblib.dump(nb_model, 'model/naive_bayes.pkl')
print("✓ Naive Bayes trained and saved")

# Model 5: Random Forest Classifier
print("\n" + "="*60)
print("5. Training Random Forest Classifier...")
print("="*60)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
y_pred_proba_rf = rf_model.predict_proba(X_test)
results['Random Forest'] = calculate_metrics(y_test, y_pred_rf, y_pred_proba_rf)
joblib.dump(rf_model, 'model/random_forest.pkl')
print("✓ Random Forest trained and saved")

# Model 6: XGBoost Classifier
print("\n" + "="*60)
print("6. Training XGBoost Classifier...")
print("="*60)
xgb_model = XGBClassifier(random_state=42, eval_metric='mlogloss', max_depth=6)
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)
y_pred_proba_xgb = xgb_model.predict_proba(X_test)
results['XGBoost'] = calculate_metrics(y_test, y_pred_xgb, y_pred_proba_xgb)
joblib.dump(xgb_model, 'model/xgboost.pkl')
print("✓ XGBoost trained and saved")

# Display Results Summary
print("\n" + "="*80)
print("EVALUATION METRICS SUMMARY")
print("="*80)

# Create results DataFrame
metrics_df = pd.DataFrame(results).T
metrics_df = metrics_df.round(4)

print("\n" + metrics_df.to_string())

# Save results to CSV
metrics_df.to_csv('model/evaluation_results.csv')
print("\n✓ Results saved to model/evaluation_results.csv")

# Print detailed classification reports
print("\n" + "="*80)
print("DETAILED CLASSIFICATION REPORTS")
print("="*80)

models_dict = {
    'Logistic Regression': (y_pred_lr, y_test),
    'Decision Tree': (y_pred_dt, y_test),
    'K-Nearest Neighbor': (y_pred_knn, y_test),
    'Naive Bayes': (y_pred_nb, y_test),
    'Random Forest': (y_pred_rf, y_test),
    'XGBoost': (y_pred_xgb, y_test)
}

for model_name, (y_pred, y_true) in models_dict.items():
    print(f"\n{model_name}:")
    print(classification_report(y_true, y_pred, target_names=le_target.classes_, zero_division=0))

print("\n" + "="*80)
print("All models trained and saved successfully!")
print("="*80)
