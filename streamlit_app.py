"""
Streamlit App for ML Classification Models Evaluation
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
        le_target = joblib.load('model/label_encoder_target.pkl')
        return scaler, le_gender, le_target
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

# Load data
@st.cache_data
def load_data():
    """Load and preprocess dataset"""
    df = pd.read_csv('Fitness_Health_Tracking_Dataset_with_Missing_Values.csv')
    df.columns = df.columns.str.replace('\ufeff', '')
    return df

# Load components
scaler, le_gender, le_target = load_preprocessors()
models = load_models()
df = load_data()

# Sidebar
st.sidebar.header("📊 Navigation")
page = st.sidebar.selectbox(
    "Choose a page",
    ["Model Evaluation", "Compare Models", "Make Prediction"]
)

# Feature columns
feature_columns = ['Age', 'Gender', 'Height (cm)', 'Weight (kg)', 
                   'Steps_Taken', 'Calories_Burned', 'Hours_Slept', 
                   'Water_Intake (Liters)', 'Active_Minutes', 
                   'Heart_Rate (bpm)', 'Stress_Level (1-10)']

if page == "Model Evaluation":
    st.header("📈 Model Evaluation Metrics")
    
    # Load evaluation results if available
    if os.path.exists('model/evaluation_results.csv'):
        results_df = pd.read_csv('model/evaluation_results.csv', index_col=0)
        
        # Display metrics table
        st.subheader("Evaluation Metrics Summary")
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
        st.warning("Evaluation results not found. Please run `train_models.py` first.")

elif page == "Compare Models":
    st.header("🔍 Compare All Models")
    
    if len(models) == 0:
        st.error("No models found. Please train models first.")
    else:
        # Create comparison dataframe
        comparison_data = []
        
        for model_name in models.keys():
            comparison_data.append({
                'Model': model_name,
                'Status': '✓ Trained'
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True)
        
        st.info(f"📦 Total models loaded: {len(models)}")
        st.info("💡 All models are ready for evaluation and prediction!")

elif page == "Make Prediction":
    st.header("🔮 Make Predictions")
    
    if len(models) == 0:
        st.error("No models found. Please train models first.")
    else:
        st.subheader("Enter Feature Values")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.number_input("Age", min_value=1, max_value=120, value=25)
            gender = st.selectbox("Gender", ['Male', 'Female'])
            height = st.number_input("Height (cm)", min_value=50.0, max_value=250.0, value=170.0)
            weight = st.number_input("Weight (kg)", min_value=20.0, max_value=200.0, value=70.0)
        
        with col2:
            steps = st.number_input("Steps Taken", min_value=0, max_value=50000, value=10000)
            calories = st.number_input("Calories Burned", min_value=0, max_value=10000, value=2000)
            hours_slept = st.number_input("Hours Slept", min_value=0.0, max_value=24.0, value=7.0)
            water_intake = st.number_input("Water Intake (Liters)", min_value=0.0, max_value=10.0, value=2.0)
        
        with col3:
            active_minutes = st.number_input("Active Minutes", min_value=0, max_value=500, value=60)
            heart_rate = st.number_input("Heart Rate (bpm)", min_value=40, max_value=200, value=75)
            stress_level = st.number_input("Stress Level (1-10)", min_value=1, max_value=10, value=5)
        
        # Prepare input data
        input_data = pd.DataFrame({
            'Age': [age],
            'Gender': [gender],
            'Height (cm)': [height],
            'Weight (kg)': [weight],
            'Steps_Taken': [steps],
            'Calories_Burned': [calories],
            'Hours_Slept': [hours_slept],
            'Water_Intake (Liters)': [water_intake],
            'Active_Minutes': [active_minutes],
            'Heart_Rate (bpm)': [heart_rate],
            'Stress_Level (1-10)': [stress_level]
        })
        
        # Encode gender
        input_data['Gender'] = le_gender.transform(input_data['Gender'])
        
        # Make predictions
        if st.button("🔮 Predict Mood", type="primary"):
            st.subheader("Prediction Results")
            
            predictions = {}
            probabilities = {}
            
            for model_name, model in models.items():
                try:
                    # Check if model needs scaled input
                    if model_name in ['Logistic Regression', 'K-Nearest Neighbor', 'Naive Bayes']:
                        input_scaled = scaler.transform(input_data)
                        pred = model.predict(input_scaled)[0]
                        pred_proba = model.predict_proba(input_scaled)[0]
                    else:
                        pred = model.predict(input_data)[0]
                        pred_proba = model.predict_proba(input_data)[0]
                    
                    predictions[model_name] = le_target.inverse_transform([pred])[0]
                    probabilities[model_name] = dict(zip(le_target.classes_, pred_proba))
                except Exception as e:
                    st.error(f"Error with {model_name}: {str(e)}")
            
            # Display predictions
            pred_df = pd.DataFrame({
                'Model': list(predictions.keys()),
                'Predicted Mood': list(predictions.values())
            })
            st.dataframe(pred_df, use_container_width=True)
            
            # Display probabilities
            st.subheader("Prediction Probabilities")
            prob_df = pd.DataFrame(probabilities).T
            prob_df.columns = le_target.classes_
            st.dataframe(prob_df, use_container_width=True)
            
            # Visualization
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.flatten()
            
            for idx, (model_name, probs) in enumerate(probabilities.items()):
                ax = axes[idx]
                classes = list(probs.keys())
                values = list(probs.values())
                ax.bar(classes, values, color='steelblue')
                ax.set_title(f'{model_name}')
                ax.set_ylabel('Probability')
                ax.set_ylim([0, 1])
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
            
            plt.tight_layout()
            st.pyplot(fig)

# Footer
st.markdown("---")
st.markdown("**Dataset:** Fitness Health Tracking Dataset with Missing Values")
st.markdown("**Target Variable:** Mood (Happy, Neutral, Sad, Stressed)")
st.markdown("**Models:** Logistic Regression, Decision Tree, KNN, Naive Bayes, Random Forest, XGBoost")
