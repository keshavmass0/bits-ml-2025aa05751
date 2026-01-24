"""
Streamlit App for ML Classification Models Evaluation
Includes all required features:
a. Dataset upload option (CSV) - for test data
b. Model selection dropdown
c. Display of evaluation metrics
d. Confusion matrix and classification report
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, 
    recall_score, f1_score, matthews_corrcoef,
    classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="ML Classification Models Evaluation",
    page_icon="🤖",
    layout="wide"
)

# Title
st.title("🤖 Machine Learning Classification Models Evaluation")
st.markdown("---")

# Check if models exist
model_dir = 'model'
if not os.path.exists(model_dir):
    st.error("⚠️ Models not found! Please run `train_models.py` first to train the models.")
    st.stop()

# Load preprocessors
@st.cache_resource
def load_preprocessors():
    """Load preprocessor components"""
    try:
        scaler = joblib.load('model/scaler.pkl')
        le_gender = joblib.load('model/label_encoder_gender.pkl')
        le_workout = joblib.load('model/label_encoder_workout.pkl')
        le_target = joblib.load('model/label_encoder_target.pkl')
        return scaler, le_gender, le_workout, le_target
    except:
        st.error("Error loading preprocessors. Please train models first.")
        st.stop()

# Load models
@st.cache_resource
def load_models():
    """Load all trained models"""
    models = {}
    model_files = {
        'Logistic Regression': 'model/logistic_regression.pkl',
        'Decision Tree': 'model/decision_tree.pkl',
        'K-Nearest Neighbor': 'model/knn.pkl',
        'Naive Bayes': 'model/naive_bayes.pkl',
        'Random Forest': 'model/random_forest.pkl',
        'XGBoost': 'model/xgboost.pkl'
    }
    
    for name, path in model_files.items():
        if os.path.exists(path):
            models[name] = joblib.load(path)
    
    return models

# Load default data
@st.cache_data
def load_default_data():
    """Load default dataset"""
    try:
        df = pd.read_csv('Fitness_Health_Tracking_Dataset_with_Missing_Values.csv')
        df.columns = df.columns.str.replace('\ufeff', '')
        return df
    except:
        return None

# Feature columns (defined early for validation)
feature_columns = ['Age', 'Gender', 'Height (cm)', 'Weight (kg)', 
                   'Steps_Taken', 'Calories_Burned', 'Hours_Slept', 
                   'Water_Intake (Liters)', 'Active_Minutes', 
                   'Heart_Rate (bpm)', 'Workout_Type', 'Stress_Level (1-10)']

# Load components
scaler, le_gender, le_workout, le_target = load_preprocessors()
models = load_models()
default_df = load_default_data()

# Verify model compatibility
if scaler.n_features_in_ != len(feature_columns):
    st.error(f"⚠️ **Model Compatibility Issue Detected!**\n\n"
             f"The loaded models were trained with **{scaler.n_features_in_} features**, "
             f"but the current code expects **{len(feature_columns)} features**.\n\n"
             f"**Solution:** Please retrain the models by running `python train_models.py` "
             f"and ensure all model files (including `label_encoder_workout.pkl`) are pushed to git and redeployed.\n\n"
             f"**For Streamlit Cloud:** Clear the app cache and redeploy to ensure new models are loaded.")
    st.stop()

# Additional validation: Test one model with dummy data to catch feature mismatch early
try:
    import numpy as np
    test_data = np.zeros((1, len(feature_columns)))
    test_scaled = scaler.transform(test_data)
    test_model = list(models.values())[0]
    _ = test_model.predict(test_scaled[:1])
except ValueError as e:
    if "feature" in str(e).lower():
        st.error(f"⚠️ **Model Feature Mismatch Detected!**\n\n"
                 f"The models on this deployment appear to be incompatible with the current code.\n\n"
                 f"**Error:** {str(e)}\n\n"
                 f"**Solution:**\n"
                 f"1. Ensure all model files are committed and pushed to the repository\n"
                 f"2. On Streamlit Cloud: Go to Settings → Clear cache → Redeploy\n"
                 f"3. Or manually trigger a redeploy to load the latest models")
        st.stop()
except Exception:
    pass  # Other errors are fine, we just want to catch feature mismatches

# Sidebar
st.sidebar.header("📊 Navigation")
page = st.sidebar.selectbox(
    "Choose a page",
    ["Model Evaluation", "Upload Test Data & Evaluate"]
)

if page == "Model Evaluation":
    st.header("📈 Model Evaluation Metrics")
    
    # Feature b: Model selection dropdown
    st.subheader("Select Model")
    selected_model = st.selectbox(
        "Choose a model to evaluate:",
        list(models.keys()) + ["All Models"],
        key="model_selector"
    )
    
    # Load evaluation results if available
    if os.path.exists('model/evaluation_results.csv'):
        results_df = pd.read_csv('model/evaluation_results.csv', index_col=0)
        
        # Feature c: Display of evaluation metrics
        st.subheader("📊 Evaluation Metrics")
        
        if selected_model == "All Models":
            # Display all models
            st.dataframe(results_df, use_container_width=True)
            
            # Visualization
            st.subheader("Metrics Visualization")
            
            col1, col2 = st.columns(2)
            
            with col1:
                metric_choice = st.selectbox(
                    "Select metric to visualize",
                    ['Accuracy', 'AUC Score', 'Precision', 'Recall', 'F1 Score', 'MCC Score']
                )
            
            with col2:
                chart_type = st.selectbox("Chart type", ["Bar Chart", "Horizontal Bar"])
            
            fig, ax = plt.subplots(figsize=(10, 6))
            if chart_type == "Bar Chart":
                results_df[metric_choice].plot(kind='bar', ax=ax, color='steelblue')
                ax.set_ylabel(metric_choice)
                ax.set_xlabel('Model')
                ax.set_title(f'{metric_choice} Comparison Across Models')
                plt.xticks(rotation=45, ha='right')
            else:
                results_df[metric_choice].plot(kind='barh', ax=ax, color='steelblue')
                ax.set_xlabel(metric_choice)
                ax.set_ylabel('Model')
                ax.set_title(f'{metric_choice} Comparison Across Models')
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # Heatmap of all metrics
            st.subheader("Metrics Heatmap")
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            sns.heatmap(results_df.T, annot=True, fmt='.4f', cmap='YlOrRd', ax=ax2)
            ax2.set_title('All Metrics Heatmap')
            plt.tight_layout()
            st.pyplot(fig2)
        else:
            # Display selected model metrics
            if selected_model in results_df.index:
                model_metrics = results_df.loc[selected_model]
                
                # Display metrics in columns
                col1, col2, col3 = st.columns(3)
                col4, col5, col6 = st.columns(3)
                
                with col1:
                    st.metric("Accuracy", f"{model_metrics['Accuracy']:.4f}")
                with col2:
                    st.metric("AUC Score", f"{model_metrics['AUC Score']:.4f}")
                with col3:
                    st.metric("Precision", f"{model_metrics['Precision']:.4f}")
                with col4:
                    st.metric("Recall", f"{model_metrics['Recall']:.4f}")
                with col5:
                    st.metric("F1 Score", f"{model_metrics['F1 Score']:.4f}")
                with col6:
                    st.metric("MCC Score", f"{model_metrics['MCC Score']:.4f}")
                
                # Feature d: Confusion Matrix and Classification Report
                st.subheader("📋 Classification Report & Confusion Matrix")
                
                # Load test data to generate confusion matrix
                if default_df is not None:
                    # Preprocess default data
                    X_default = default_df[feature_columns].copy()
                    y_default = default_df['Mood'].copy()
                    
                    # Handle missing values
                    numerical_cols = ['Age', 'Height (cm)', 'Weight (kg)', 'Steps_Taken', 
                                      'Calories_Burned', 'Hours_Slept', 'Water_Intake (Liters)', 
                                      'Active_Minutes', 'Heart_Rate (bpm)', 'Stress_Level (1-10)']
                    for col in numerical_cols:
                        X_default[col] = pd.to_numeric(X_default[col], errors='coerce')
                        X_default[col] = X_default[col].fillna(X_default[col].median())
                    
                    categorical_cols = ['Gender', 'Workout_Type']
                    for col in categorical_cols:
                        mode_value = X_default[col].mode()[0] if not X_default[col].mode().empty else 'Unknown'
                        X_default[col] = X_default[col].fillna(mode_value)
                    
                    # Encode
                    X_default['Gender'] = le_gender.transform(X_default['Gender'])
                    X_default['Workout_Type'] = le_workout.transform(X_default['Workout_Type'])
                    y_default_encoded = le_target.transform(y_default)
                    
                    # Ensure columns are in the correct order (same as training) before scaling/prediction
                    X_default = X_default[feature_columns]
                    
                    # Verify feature count matches
                    if X_default.shape[1] != len(feature_columns):
                        st.error(f"❌ Feature count mismatch! Expected {len(feature_columns)} features, got {X_default.shape[1]}")
                        st.stop()
                    
                    # Get predictions
                    model = models[selected_model]
                    if selected_model in ['Logistic Regression', 'K-Nearest Neighbor', 'Naive Bayes']:
                        # Convert to numpy array and ensure correct shape
                        X_default_array = X_default.values
                        if X_default_array.shape[1] != scaler.n_features_in_:
                            st.error(f"❌ Scaler expects {scaler.n_features_in_} features, but got {X_default_array.shape[1]}. Please retrain models with the updated feature set.")
                            st.stop()
                        X_default_scaled = scaler.transform(X_default_array)
                        y_pred = model.predict(X_default_scaled)
                    else:
                        # For tree-based models, ensure column order matches training
                        X_default_array = X_default.values
                        y_pred = model.predict(X_default_array)
                    
                    # Confusion Matrix
                    st.subheader("Confusion Matrix")
                    cm = confusion_matrix(y_default_encoded, y_pred)
                    
                    fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
                               xticklabels=le_target.classes_,
                               yticklabels=le_target.classes_)
                    ax_cm.set_xlabel('Predicted')
                    ax_cm.set_ylabel('Actual')
                    ax_cm.set_title(f'Confusion Matrix - {selected_model}')
                    plt.tight_layout()
                    st.pyplot(fig_cm)
                    
                    # Classification Report
                    st.subheader("Classification Report")
                    report = classification_report(
                        y_default_encoded, y_pred,
                        target_names=le_target.classes_,
                        output_dict=True,
                        zero_division=0
                    )
                    
                    # Convert to DataFrame for better display
                    report_df = pd.DataFrame(report).transpose()
                    st.dataframe(report_df, use_container_width=True)
                    
                    # Also show as text
                    st.text(classification_report(
                        y_default_encoded, y_pred,
                        target_names=le_target.classes_,
                        zero_division=0
                    ))
    else:
        st.warning("Evaluation results not found. Please run `train_models.py` first.")

elif page == "Upload Test Data & Evaluate":
    st.header("📤 Upload Test Data & Evaluate Models")
    
    # Download test.csv file option
    st.subheader("📥 Download Test Dataset")
    if os.path.exists('test.csv'):
        with open('test.csv', 'rb') as f:
            csv_data = f.read()
        st.download_button(
            label="⬇️ Download test.csv",
            data=csv_data,
            file_name="test.csv",
            mime="text/csv",
            help="Download the test dataset CSV file (600 rows, 16 columns) to use for model evaluation"
        )
        st.info("💡 Download the test.csv file to use for testing. It contains 600 rows with all 16 columns matching the training dataset structure.")
    else:
        st.warning("⚠️ test.csv file not found. Please ensure test.csv exists in the project directory.")
    
    st.markdown("---")
    
    # Feature a: Dataset upload option (CSV) - for test data only
    st.subheader("Upload Test Dataset (CSV)")
    st.info("💡 Upload a CSV file with test data. The file should contain the same features as the training dataset.")
    
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=['csv'],
        help="Upload test data CSV file. Should contain features: Age, Gender, Height (cm), Weight (kg), Steps_Taken, Calories_Burned, Hours_Slept, Water_Intake (Liters), Active_Minutes, Heart_Rate (bpm), Workout_Type, Stress_Level (1-10), and Mood (target variable)"
    )
    
    if uploaded_file is not None:
        try:
            # Read uploaded file
            test_df = pd.read_csv(uploaded_file)
            test_df.columns = test_df.columns.str.replace('\ufeff', '')
            
            st.success(f"✅ File uploaded successfully! Shape: {test_df.shape}")
            
            # Display first few rows
            st.subheader("Preview of Uploaded Data")
            st.dataframe(test_df.head(), use_container_width=True)
            
            # Check if required columns exist
            required_cols = feature_columns + ['Mood']
            missing_cols = [col for col in required_cols if col not in test_df.columns]
            
            if missing_cols:
                st.error(f"❌ Missing required columns: {', '.join(missing_cols)}")
            else:
                st.success("✅ All required columns are present!")
                
                # Feature b: Model selection dropdown
                st.subheader("Select Model for Evaluation")
                selected_model = st.selectbox(
                    "Choose a model to evaluate on test data:",
                    list(models.keys()),
                    key="test_model_selector"
                )
                
                if st.button("🔍 Evaluate Model on Test Data", type="primary"):
                    # Preprocess test data
                    X_test = test_df[feature_columns].copy()
                    y_test = test_df['Mood'].copy()
                    
                    # Handle missing values
                    numerical_cols = ['Age', 'Height (cm)', 'Weight (kg)', 'Steps_Taken', 
                                      'Calories_Burned', 'Hours_Slept', 'Water_Intake (Liters)', 
                                      'Active_Minutes', 'Heart_Rate (bpm)', 'Stress_Level (1-10)']
                    for col in numerical_cols:
                        X_test[col] = pd.to_numeric(X_test[col], errors='coerce')
                        X_test[col] = X_test[col].fillna(X_test[col].median())
                    
                    categorical_cols = ['Gender', 'Workout_Type']
                    for col in categorical_cols:
                        mode_value = X_test[col].mode()[0] if not X_test[col].mode().empty else 'Unknown'
                        X_test[col] = X_test[col].fillna(mode_value)
                    
                    # Encode
                    X_test['Gender'] = le_gender.transform(X_test['Gender'])
                    X_test['Workout_Type'] = le_workout.transform(X_test['Workout_Type'])
                    y_test_encoded = le_target.transform(y_test)
                    
                    # Ensure columns are in the correct order (same as training) before scaling/prediction
                    X_test = X_test[feature_columns]
                    
                    # Verify feature count matches
                    if X_test.shape[1] != len(feature_columns):
                        st.error(f"❌ Feature count mismatch! Expected {len(feature_columns)} features, got {X_test.shape[1]}")
                        st.stop()
                    
                    # Get model and predictions
                    model = models[selected_model]
                    if selected_model in ['Logistic Regression', 'K-Nearest Neighbor', 'Naive Bayes']:
                        # Convert to numpy array and ensure correct shape
                        X_test_array = X_test.values
                        if X_test_array.shape[1] != scaler.n_features_in_:
                            st.error(f"❌ Scaler expects {scaler.n_features_in_} features, but got {X_test_array.shape[1]}. Please retrain models with the updated feature set.")
                            st.stop()
                        X_test_scaled = scaler.transform(X_test_array)
                        y_pred = model.predict(X_test_scaled)
                        y_pred_proba = model.predict_proba(X_test_scaled)
                    else:
                        # For tree-based models, ensure column order matches training
                        X_test_array = X_test.values
                        y_pred = model.predict(X_test_array)
                        y_pred_proba = model.predict_proba(X_test_array)
                    
                    # Feature c: Display evaluation metrics
                    st.subheader("📊 Evaluation Metrics on Test Data")
                    
                    # Calculate metrics
                    accuracy = accuracy_score(y_test_encoded, y_pred)
                    auc = roc_auc_score(y_test_encoded, y_pred_proba, multi_class='ovr', average='weighted')
                    precision = precision_score(y_test_encoded, y_pred, average='weighted', zero_division=0)
                    recall = recall_score(y_test_encoded, y_pred, average='weighted', zero_division=0)
                    f1 = f1_score(y_test_encoded, y_pred, average='weighted', zero_division=0)
                    mcc = matthews_corrcoef(y_test_encoded, y_pred)
                    
                    # Display metrics
                    col1, col2, col3 = st.columns(3)
                    col4, col5, col6 = st.columns(3)
                    
                    with col1:
                        st.metric("Accuracy", f"{accuracy:.4f}")
                    with col2:
                        st.metric("AUC Score", f"{auc:.4f}")
                    with col3:
                        st.metric("Precision", f"{precision:.4f}")
                    with col4:
                        st.metric("Recall", f"{recall:.4f}")
                    with col5:
                        st.metric("F1 Score", f"{f1:.4f}")
                    with col6:
                        st.metric("MCC Score", f"{mcc:.4f}")
                    
                    # Feature d: Confusion Matrix and Classification Report
                    st.subheader("📋 Classification Report & Confusion Matrix")
                    
                    # Confusion Matrix
                    st.subheader("Confusion Matrix")
                    cm = confusion_matrix(y_test_encoded, y_pred)
                    
                    fig_cm, ax_cm = plt.subplots(figsize=(8, 6))
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm,
                               xticklabels=le_target.classes_,
                               yticklabels=le_target.classes_)
                    ax_cm.set_xlabel('Predicted')
                    ax_cm.set_ylabel('Actual')
                    ax_cm.set_title(f'Confusion Matrix - {selected_model} (Test Data)')
                    plt.tight_layout()
                    st.pyplot(fig_cm)
                    
                    # Classification Report
                    st.subheader("Classification Report")
                    report = classification_report(
                        y_test_encoded, y_pred,
                        target_names=le_target.classes_,
                        output_dict=True,
                        zero_division=0
                    )
                    
                    # Convert to DataFrame for better display
                    report_df = pd.DataFrame(report).transpose()
                    st.dataframe(report_df, use_container_width=True)
                    
                    # Also show as text
                    st.text(classification_report(
                        y_test_encoded, y_pred,
                        target_names=le_target.classes_,
                        zero_division=0
                    ))
                    
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
            st.info("Please ensure the CSV file is properly formatted and contains all required columns.")

# Footer
st.markdown("---")
st.markdown("**Dataset:** Fitness Health Tracking Dataset with Missing Values")
st.markdown("**Target Variable:** Mood (Happy, Neutral, Sad, Stressed)")
st.markdown("**Models:** Logistic Regression, Decision Tree, KNN, Naive Bayes, Random Forest, XGBoost")
