import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import preprocessing

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import numpy as np
from sklearn import metrics
import warnings
warnings.filterwarnings('ignore')

df = preprocessing.df

y = df["Churn"]
X = df.drop(columns=["Churn", "customerID"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)

rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)
rf_classifier.fit(X_train, y_train)

y_pred = rf_classifier.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy:.2f}")
print("\nClassification Report:\n", classification_rep)

sample = X_test.iloc[0:1]
prediction = rf_classifier.predict(sample)

sample_dict = sample.iloc[0].to_dict()
print(f"\nSample User: {sample_dict}")
print(f"Predicted Retention: {'Retained' if prediction[0] == 1 else 'Churned'}")

probs = rf_classifier.predict_proba(X_test)[:, 1]   # P(churn) for each row
sorted_probs = np.sort(probs)[::-1]       # descending

auc = metrics.roc_auc_score(y_test, probs)
print(f"ROC AUC: {auc:.4f}")