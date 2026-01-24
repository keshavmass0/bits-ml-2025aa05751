# 1. GitHub Repository Link containing
https://github.com/keshavmass0/bits-ml-2025aa05751

# 2. Live Streamlit App Link
https://2025aa05751.streamlit.app/

# 3. Screenshot
<img width="1512" height="982" alt="image" src="https://github.com/user-attachments/assets/cb6f182c-26c4-45fe-a6e0-45852e32f085" />
<img width="1512" height="982" alt="image" src="https://github.com/user-attachments/assets/a4f11057-4227-462f-bc1e-3f75e6d7863f" />



#  Readme vvv
# Machine Learning Classification Assignment

## a. Problem Statement

The objective of this project is to predict an individual's mood based on various health and fitness metrics. This is a **multi-class classification problem** where we aim to classify mood into one of four categories: **Happy**, **Neutral**, **Sad**, or **Stressed**.

The problem involves analyzing patterns in health and fitness data (such as steps taken, calories burned, sleep hours, heart rate, stress levels, etc.) to understand how these factors correlate with an individual's emotional state. This can be valuable for:
- Health monitoring applications
- Wellness tracking systems
- Personalized health recommendations
- Understanding the relationship between physical activity and mental well-being

We implement and compare **6 different machine learning classification models** to find the best approach for mood prediction, evaluating each model using multiple performance metrics.

---

## b. Dataset Description

**Dataset Name:** Fitness Health Tracking Dataset with Missing Values

**Dataset Characteristics:**
- **Total Instances:** 36,500
- **Number of Features:** 12 features (excluding ID, Name, Date, and target variable)
- **Target Variable:** Mood (Multi-class classification)
- **Number of Classes:** 4 classes
  - Happy
  - Neutral
  - Sad
  - Stressed

**Features Used:**
1. Age
2. Gender (categorical: Male/Female)
3. Height (cm)
4. Weight (kg)
5. Steps_Taken
6. Calories_Burned
7. Hours_Slept
8. Water_Intake (Liters)
9. Active_Minutes
10. Heart_Rate (bpm)
11. Workout_Type (categorical: e.g., Yoga, Cardio, etc.)
12. Stress_Level (1-10 scale)

**Data Preprocessing:**
- Missing values in numerical features were filled with median values
- Missing values in categorical features (Gender, Workout_Type) were filled with mode values
- Gender and Workout_Type were label-encoded
- Target variable (Mood) was label-encoded
- Features were standardized for models requiring scaling (Logistic Regression, KNN, Naive Bayes)
- Train-test split: 80% training (29,200 instances), 20% testing (7,300 instances)
- Stratified split was used to maintain class distribution

---

## c. Models Used

This project implements **6 machine learning classification models** to predict mood based on health and fitness metrics. Each model was trained on the same dataset and evaluated using the same test set to ensure fair comparison.

### Model Descriptions:

1. **Logistic Regression** - A linear classification model that uses logistic function to model the probability of each class. Features are standardized before training.

2. **Decision Tree** - A non-linear tree-based model that splits data based on feature values to create decision rules. Uses unscaled features.

3. **kNN (K-Nearest Neighbor)** - An instance-based learning algorithm that classifies based on the k nearest neighbors in the feature space. Features are standardized.

4. **Naive Bayes** - A probabilistic classifier based on Bayes' theorem with the assumption of feature independence. Uses Gaussian distribution for continuous features. Features are standardized.

5. **Random Forest (Ensemble)** - An ensemble method that combines multiple decision trees using bagging. Uses unscaled features and aggregates predictions from 100 trees.

6. **XGBoost (Ensemble)** - A gradient boosting ensemble method that sequentially builds models to correct errors from previous models. Uses unscaled features and gradient boosting framework.

### Evaluation Metrics:

The following metrics were calculated for each model:
- **Accuracy**: Overall correctness of predictions
- **AUC**: Area Under the ROC Curve (one-vs-rest for multi-class classification)
- **Precision**: Weighted average precision across all classes
- **Recall**: Weighted average recall across all classes
- **F1**: Weighted average F1 score across all classes
- **MCC**: Matthews Correlation Coefficient (balanced measure for multi-class classification)

### Comparison Table

The following table presents the evaluation metrics for all 6 models:

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---------------|----------|-----|-----------|--------|----|----|
| Logistic Regression | 0.2553 | 0.4992 | 0.2556 | 0.2553 | 0.2445 | 0.0057 |
| Decision Tree | 0.2493 | 0.5012 | 0.2498 | 0.2493 | 0.2491 | -0.0009 |
| kNN | 0.2495 | 0.4989 | 0.2495 | 0.2495 | 0.2448 | -0.0006 |
| Naive Bayes | 0.2512 | 0.4997 | 0.2504 | 0.2512 | 0.2423 | 0.0003 |
| Random Forest (Ensemble) | 0.2486 | 0.4954 | 0.2484 | 0.2486 | 0.2449 | -0.0027 |
| XGBoost (Ensemble) | 0.2442 | 0.4959 | 0.2443 | 0.2442 | 0.2441 | -0.0079 |

### Model Performance Analysis:

- **Best Accuracy**: Logistic Regression (0.2553)
- **Best AUC Score**: Decision Tree (0.5012)
- **Best Precision**: Logistic Regression (0.2556)
- **Best Recall**: Naive Bayes (0.2512)
- **Best F1 Score**: Logistic Regression (0.2445)
- **Best MCC Score**: Logistic Regression (0.0057)

### Observations on Model Performance

Add your observations on the performance of each model on the chosen dataset. [3 marks]

| ML Model Name | Observation about model performance |
|---------------|-------------------------------------|
| Logistic Regression | Logistic Regression achieved the best overall performance with the highest accuracy (0.2553), precision (0.2556), F1 score (0.2445), and MCC score (0.0057). Despite being a linear model, it outperformed more complex ensemble methods, suggesting that the relationship between features and mood may have some linear components. The model shows consistent performance across all metrics, indicating stable predictions. However, the overall accuracy is relatively low (~25%), which suggests the problem is challenging and features may have limited predictive power for mood classification. |
| Decision Tree | Decision Tree achieved the highest AUC score (0.5012) among all models, indicating better class separation capability. However, it shows slightly lower accuracy (0.2493) compared to Logistic Regression. The model's performance is balanced across precision and recall, with an MCC score close to zero (-0.0009), suggesting near-random performance. The tree-based approach captures non-linear relationships but may be prone to overfitting or underfitting given the complexity of mood prediction. The model's simplicity makes it interpretable, but its performance suggests that single decision trees may not be sufficient for this multi-class problem. |
| kNN | K-Nearest Neighbor shows moderate performance with accuracy of 0.2495, very close to Decision Tree. The model demonstrates balanced precision and recall (both 0.2495), indicating consistent performance across classes. However, the AUC score (0.4989) is slightly below 0.5, suggesting the model performs worse than random in some aspects. The MCC score (-0.0006) is negative but close to zero, indicating minimal correlation between predictions and actual values. The instance-based learning approach may struggle with the high-dimensional feature space and the complexity of mood prediction, as it relies on local similarity which may not capture global patterns effectively. |
| Naive Bayes | Naive Bayes achieved the best recall (0.2512) among all models, indicating it is better at identifying true positive cases across all mood classes. The model shows balanced performance with accuracy of 0.2512 and precision of 0.2504. The AUC score (0.4997) is close to 0.5, suggesting marginal improvement over random guessing. The positive MCC score (0.0003) is the second-best after Logistic Regression, indicating a slight positive correlation. However, the F1 score (0.2423) is the lowest among all models, suggesting that while recall is good, precision-recall balance could be improved. The independence assumption of Naive Bayes may not hold for this dataset, limiting its effectiveness. |
| Random Forest (Ensemble) | Random Forest, despite being an ensemble method, shows lower performance than expected with accuracy of 0.2486, which is lower than simpler models like Logistic Regression and Naive Bayes. The AUC score (0.4954) is the lowest among all models, and the MCC score (-0.0027) is negative, indicating worse-than-random performance in some aspects. This is surprising for an ensemble method, which typically performs better. The model may be suffering from overfitting to the training data or the features may not contain strong enough signals for the ensemble to leverage. The aggregation of 100 decision trees does not seem to provide significant improvement, suggesting that the underlying decision trees may be making similar errors or the feature space may not benefit from ensemble diversity. |
| XGBoost (Ensemble) | XGBoost shows the lowest overall performance among all models with accuracy of 0.2442, which is unexpected for a gradient boosting ensemble method known for high performance. The model has the lowest MCC score (-0.0079), indicating the worst correlation between predictions and actual values. All metrics (precision, recall, F1) are consistently low, suggesting the model struggles with this particular problem. The gradient boosting approach, which typically excels with complex non-linear relationships, may be overfitting or the features may not provide sufficient signal for the boosting algorithm to learn meaningful patterns. The low performance across all metrics suggests that XGBoost may require more tuning (learning rate, depth, regularization) or that the problem complexity does not align well with gradient boosting assumptions for this dataset. |

**Overall Observations:**
- All models show relatively low performance (accuracy ~24-25%), suggesting that predicting mood from health and fitness metrics alone is a challenging problem.
- The MCC scores are very close to zero for most models, indicating near-random performance, which may suggest that the features have limited predictive power for mood classification.
- Surprisingly, the simpler linear model (Logistic Regression) outperformed complex ensemble methods (Random Forest, XGBoost), which is uncommon and suggests that the problem may benefit from linear relationships or that ensemble methods are overfitting.
- The low performance across all models indicates that additional features, feature engineering, or domain knowledge may be needed to improve mood prediction accuracy.

---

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

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd bits-ml-2025aa05751
   ```

2. **Create and activate virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On macOS/Linux
   # or
   venv\Scripts\activate  # On Windows
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Train the models:**
   ```bash
   python train_models.py
   ```

## Usage

### Train Models

```bash
source venv/bin/activate
python train_models.py
```

### Run Streamlit App

```bash
source venv/bin/activate
streamlit run streamlit_app.py
```

**Download Test Data:** The Streamlit app includes a download button on the "Upload Test Data & Evaluate" page to download the test.csv file (600 rows, 16 columns) for testing model evaluation on new data.
Users can download the test dataset and then upload it (or their own CSV file) to evaluate model performance.

## Requirements

- Python 3.8 or higher
- All dependencies listed in `requirements.txt`
- Cross-platform compatible (Intel, AMD, ARM processors)

## Author

ML Assignment - Classification Models Implementation

## License

This project is for educational purposes.
