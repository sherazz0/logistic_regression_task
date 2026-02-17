import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve, precision_recall_curve

# 1. Choose a binary classification dataset
# Using the Breast Cancer Wisconsin (Diagnostic) dataset
print("Loading Breast Cancer dataset...")
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

# Check class balance
print(f"Class distribution:\n{y.value_counts()}")

# Save dataset to CSV for submission
df = pd.concat([X, y.rename('target')], axis=1)
df.to_csv('breast_cancer_data.csv', index=False)
print("Saved dataset to breast_cancer_data.csv")
# 0: Malignant, 1: Benign (in sklearn version)
# Let's map it so 1 is "Positive" (Malignant) for typical medical context if needed, 
# but sklearn's default 0=Malignant, 1=Benign.
# To make "Standard" confusion matrix interpretation where 1=Event, let's invert if we want to predict Malignancy.
# In sklearn breast_cancer: malignant = 0, benign = 1.
# Let's flip it so Malignant = 1 (Positive class), Benign = 0.
y = 1 - y 
target_names = ['Benign', 'Malignant']

# 2. Train/test split and standardize features
print("Splitting data and standardizing features...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Fit a Logistic Regression model
print("Training Logistic Regression model...")
model = LogisticRegression(random_state=42)
model.fit(X_train_scaled, y_train)

# 4. Evaluate with confusion matrix, precision, recall, ROC-AUC
y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

print("\n--- Model Evaluation (Default Threshold 0.5) ---")
cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))

roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"ROC-AUC Score: {roc_auc:.4f}")

# Visualizations
plt.figure(figsize=(12, 5))

# Confusion Matrix Heatmap
plt.subplot(1, 2, 1)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
plt.subplot(1, 2, 2)
plt.plot(fpr, tpr, label=f'Logistic Regression (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.tight_layout()
plt.savefig('evaluation_plots.png')
print("Saved evaluation_plots.png")

# 5. Tune threshold
# Let's look at Precision-Recall trade-off to pick a new threshold
# Suppose we want to minimize False Negatives (missed Malignant cases), we want high Recall.
precisions, recalls, thresholds = precision_recall_curve(y_test, y_pred_proba)

# Find threshold where Recall is at least 0.95 (just as an example of tuning)
target_recall = 0.95
# Thresholds array is one element shorter than precisions/recalls
# We look for the index where recall is just above 0.95
idx = np.where(recalls >= target_recall)[0][-1] 
# Note: recalls are sorted descending (1.0 to 0.0) typically in output of precision_recall_curve? 
# Sklearn docs: "The last precision and recall values are 1. and 0. respectively..." 
# actually it returns reversed order.
# Let's just iterate to find the optimal threshold for f1 or specific recall.

# Let's pick a threshold that maximizes F1 score
f1_scores = 2 * (precisions * recalls) / (precisions + recalls)
best_f1_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_f1_idx]

print(f"\n--- Threshold Tuning ---")
print(f"Best Threshold for F1 Score: {best_threshold:.4f}")

# Apply new threshold
y_pred_tuned = (y_pred_proba >= best_threshold).astype(int)

print(f"\nEvaluation with Tuned Threshold ({best_threshold:.4f}):")
print(classification_report(y_test, y_pred_tuned, target_names=target_names))
print("New Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_tuned))

# Sigmoid Function plotting for explanation (optional visual)
plt.figure(figsize=(6, 4))
x_sig = np.linspace(-10, 10, 100)
y_sig = 1 / (1 + np.exp(-x_sig))
plt.plot(x_sig, y_sig, label='Sigmoid Function')
plt.axhline(0.5, color='r', linestyle='--', label='Threshold 0.5')
plt.axvline(0, color='k', linestyle='-', alpha=0.3)
plt.title('Sigmoid Function')
plt.xlabel('z (Linear Combination)')
plt.ylabel('Probability')
plt.legend()
plt.grid(True)
plt.savefig('sigmoid_visualization.png')
print("Saved sigmoid_visualization.png")
