import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.model_selection import train_test_split
from sklearn import linear_model, metrics
import preprocessing
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import numpy as np
import matplotlib.pyplot as plt

df = preprocessing.df

y = df["Churn"]
X = df.drop(columns=["Churn", "customerID"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=1)

reg = make_pipeline(StandardScaler(), linear_model.LogisticRegression(max_iter=10000, random_state=0))
reg.fit(X_train, y_train)

y_pred = reg.predict(X_test)

print(f"Logistic Regression model accuracy: {metrics.accuracy_score(y_test, y_pred) * 100:.2f}%")

probs = reg.predict_proba(X_test)[:, 1]   # P(churn) for each row
sorted_probs = np.sort(probs)[::-1]       # descending
print(sorted_probs)

auc = metrics.roc_auc_score(y_test, probs)
print(f"ROC AUC: {auc:.4f}")

fpr, tpr, _ = metrics.roc_curve(y_test, probs)
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], "k--", label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

churn_by_tenure = df.groupby("tenure")["Churn"].mean()
churn_by_tenure.plot(marker="o")
plt.xlabel("Tenure (months)")
plt.ylabel("Churn rate")
plt.title("Empirical churn rate by tenure")
plt.show()