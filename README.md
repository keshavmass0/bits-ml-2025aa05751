# Machine Learning Classification Assignment

## Project Overview

This project implements 6 different machine learning classification models on a Fitness Health Tracking Dataset to predict mood based on various health and fitness metrics.

## Dataset Information

- **Dataset Name:** Fitness Health Tracking Dataset with Missing Values
- **Number of Features:** 12
- **Number of Instances:** 36,500
- **Target Variable:** Mood (Multi-class classification)
- **Classes:** Happy, Neutral, Sad, Stressed (4 classes)

### Features Used:
1. Age
2. Gender
3. Height (cm)
4. Weight (kg)
5. Steps_Taken
6. Calories_Burned
7. Hours_Slept
8. Water_Intake (Liters)
9. Active_Minutes
10. Heart_Rate (bpm)
11. Stress_Level (1-10)

## Models Implemented

1. **Logistic Regression** - Linear classification model
2. **Decision Tree Classifier** - Tree-based non-linear model
3. **K-Nearest Neighbor (KNN) Classifier** - Instance-based learning
4. **Naive Bayes Classifier (Gaussian)** - Probabilistic classifier
5. **Random Forest** - Ensemble method using multiple decision trees
6. **XGBoost** - Gradient boosting ensemble method

## Evaluation Metrics

For each model, the following metrics are calculated:

1. **Accuracy** - Overall correctness of predictions
2. **AUC Score** - Area Under the ROC Curve (one-vs-rest for multi-class)
3. **Precision** - Weighted average precision across all classes
4. **Recall** - Weighted average recall across all classes
5. **F1 Score** - Weighted average F1 score across all classes
6. **Matthews Correlation Coefficient (MCC)** - Balanced measure for multi-class classification

## Project Structure

```
project-folder/
│
├── Fitness_Health_Tracking_Dataset_with_Missing_Values.csv
├── train_models.py              # Script to train all models
├── streamlit_app.py             # Interactive Streamlit application
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
│
└── model/                        # Saved model files
    ├── logistic_regression.pkl
    ├── decision_tree.pkl
    ├── knn.pkl
    ├── naive_bayes.pkl
    ├── random_forest.pkl
    ├── xgboost.pkl
    ├── scaler.pkl                # Feature scaler
    ├── label_encoder_gender.pkl  # Gender encoder
    ├── label_encoder_target.pkl  # Target encoder
    └── evaluation_results.csv    # Evaluation metrics summary
```

## Installation

1. **Clone or download the project**

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Step 1: Train the Models

Run the training script to train all 6 models and calculate evaluation metrics:

```bash
python train_models.py
```

This will:
- Load and preprocess the dataset
- Handle missing values
- Split data into training and test sets (80/20)
- Train all 6 classification models
- Calculate all evaluation metrics
- Save trained models to the `model/` directory
- Generate evaluation results CSV file

### Step 2: Run the Streamlit App

Launch the interactive Streamlit application:

```bash
streamlit run streamlit_app.py
```

The app provides:
- **Model Evaluation:** View all evaluation metrics in tables and visualizations
- **Compare Models:** Overview of all trained models
- **Make Prediction:** Interactive interface to make predictions on new data

## Data Preprocessing

The dataset preprocessing includes:

1. **Missing Value Handling:**
   - Numerical features: Filled with median values
   - Categorical features: Filled with mode values

2. **Feature Encoding:**
   - Gender: Label encoded
   - Target (Mood): Label encoded

3. **Feature Scaling:**
   - StandardScaler applied to features for models that require scaling (Logistic Regression, KNN, Naive Bayes)
   - Tree-based models (Decision Tree, Random Forest, XGBoost) use unscaled features

4. **Train-Test Split:**
   - 80% training, 20% testing
   - Stratified split to maintain class distribution

## Model Details

### Logistic Regression
- Uses one-vs-rest strategy for multi-class classification
- Features are standardized
- Maximum iterations: 1000

### Decision Tree
- Maximum depth: 10
- Uses unscaled features
- Random state: 42

### K-Nearest Neighbor
- Number of neighbors: 5
- Features are standardized
- Uses Euclidean distance

### Naive Bayes (Gaussian)
- Assumes Gaussian distribution of features
- Features are standardized
- Suitable for continuous features

### Random Forest
- Number of estimators: 100
- Maximum depth: 10
- Uses unscaled features
- Random state: 42

### XGBoost
- Maximum depth: 6
- Uses unscaled features
- Random state: 42
- Evaluation metric: mlogloss

## Results

After training, evaluation results are saved in `model/evaluation_results.csv` with all metrics for each model. The Streamlit app provides interactive visualization of these results.

## Requirements

- Python 3.8 or higher
- All dependencies listed in `requirements.txt`

## Author

ML Assignment - Classification Models Implementation

## License

This project is for educational purposes.
