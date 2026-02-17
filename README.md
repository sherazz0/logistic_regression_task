# Binary Classification Task: Logistic Regression

## Project Overview
This project demonstrates a binary classification workflow using the **Breast Cancer Wisconsin (Diagnostic)** dataset. The goal is to predict whether a tumor is **Malignant** (positive class) or **Benign** (negative class) based on various features.

## Files
- `logistic_regression.py`: The main Python script containing the code for data processing, model training, evaluation, and visualization.
- `breast_cancer_data.csv`: The dataset saved in CSV format.
- `requirements.txt`: List of Python dependencies.
- `evaluation_plots.png`: Visualization of the Confusion Matrix and ROC Curve.
- `sigmoid_visualization.png`: Visualization of the Sigmoid function.

## Dataset
- **Name**: Breast Cancer Wisconsin (Diagnostic)
- **Source**: `sklearn.datasets`
- **Classes**: 
  - Malignant (Class 1)
  - Benign (Class 0)
- **Features**: 30 numeric features representing tumor characteristics (radius, texture, perimeter, etc.).

## Steps Performed
1.  **Data Loading**: Loaded the dataset and inverted the labels so that Malignant is the positive class (1).
2.  **Preprocessing**: Split data into training (80%) and testing (20%) sets. Applied `StandardScaler` to normalize features (Mean=0, Std=1).
3.  **Model Training**: Fitted a Logistic Regression model.
4.  **Evaluation**:
    - **Confusion Matrix**: To visualize True Positives, False Positives, etc.
    - **Classification Report**: Precision, Recall, F1-Score.
    - **ROC-AUC**: Area Under the Receiver Operating Characteristic Curve.
5.  **Threshold Tuning**: Adjusted the decision threshold to optimize the F1-score (balancing Precision and Recall).

## Concept Explanations

### Sigmoid Function
The **Sigmoid Function** (or Logistic Function) is the core activation function used in Logistic Regression to map predicted values to probabilities.
- **Formula**: $$ \sigma(z) = \frac{1}{1 + e^{-z}} $$
- **Output**: It maps any real-valued number $z$ (the output of the linear equation $w \cdot x + b$) to a value between **0 and 1**.
- **Interpretation**: The output represents the probability that a data point belongs to the Positive class (Class 1).

### Threshold Tuning
The standard decision threshold for Logistic Regression is **0.5**:
- If $P(y=1|x) \ge 0.5$, predict Class 1.
- If $P(y=1|x) < 0.5$, predict Class 0.

However, 0.5 is not always optimal.
- **High Threshold**: Increases Precision (fewer False Positives), but may decrease Recall (more False Negatives). Use this if False Positives are costly.
- **Low Threshold**: Increases Recall (fewer False Negatives), but may decrease Precision (more False Positives). Use this if missing a Positive case is dangerous (e.g., detecting cancer).

In this analysis, we tuned the threshold to maximize the **F1-Score**, finding a balance specific to our model's performance on this dataset.
