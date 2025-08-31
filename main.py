import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
import shap
import matplotlib.pyplot as plt
import seaborn as sns

# Generate synthetic data
np.random.seed(42)
n_samples = 1000
data = {
    'age': np.random.randint(20, 60, n_samples),
    'income': np.random.randint(30000, 100000, n_samples),
    'employment_length': np.random.randint(0, 15, n_samples),
    'credit_card_debt': np.random.randint(0, 10000, n_samples),
    'loan_amount': np.random.randint(1000, 50000, n_samples),
    'social_media_activity': np.random.rand(n_samples),  # Alternative data
    'online_transactions': np.random.randint(0, 50, n_samples), # Alternative data
    'defaulted': np.random.choice([0, 1], n_samples, p=[0.8, 0.2])
}
df = pd.DataFrame(data)

# Split data into features (X) and target (y)
X = df.drop('defaulted', axis=1)
y = df['defaulted']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Gradient Boosting Classifier model
model = GradientBoostingClassifier(random_state=42)
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluate the model
print("Classification Report:\n", classification_report(y_test, y_pred))
print("AUC Score:", roc_auc_score(y_test, y_prob))

# Explainable AI using SHAP
explainer = shap.Explainer(model, X_train)
shap_values = explainer(X_test)

# Summarize the effects of each feature
shap.summary_plot(shap_values, X_test)
plt.show()

# Visualize the effect of a single feature (e.g., income)
shap.dependence_plot("income", shap_values.values, X_test)
plt.show()

# Feature importance plot
feature_importance = model.feature_importances_
feature_names = X.columns
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importance})
importance_df = importance_df.sort_values('Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=importance_df)
plt.title('Feature Importance')
plt.show()