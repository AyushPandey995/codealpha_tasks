'''CodeAlpha Data Science Internship
TASK 1: Iris Flower Classification
'''

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
 
sns.set_style("whitegrid")
 
# ---------------------------------------------------------
# 1. Load Dataset
# ---------------------------------------------------------
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
 
print("Dataset shape:", df.shape)
print(df.head())
print("\nClass distribution:\n", df["species"].value_counts())
 
# ---------------------------------------------------------
# 2. Exploratory Data Analysis
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.scatterplot(data=df, x="petal length (cm)", y="petal width (cm)",
                 hue="species", ax=axes[0], palette="Set2", s=60)
axes[0].set_title("Petal Length vs Petal Width")
 
sns.scatterplot(data=df, x="sepal length (cm)", y="sepal width (cm)",
                 hue="species", ax=axes[1], palette="Set2", s=60)
axes[1].set_title("Sepal Length vs Sepal Width")
plt.tight_layout()
plt.savefig("plots/task1_eda_scatter.png", dpi=150)
plt.close()
 
plt.figure(figsize=(6, 5))
corr = df.drop(columns="species").corr()
sns.heatmap(corr, annot=True, cmap="YlGnBu", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("plots/task1_correlation.png", dpi=150)
plt.close()
 
# ---------------------------------------------------------
# 3. Train / Test Split & Scaling
# ---------------------------------------------------------
X = df[iris.feature_names]
y = iris.target
 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
 
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
 
# ---------------------------------------------------------
# 4. Train Multiple Models & Compare
# ---------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM (RBF Kernel)": SVC(kernel="rbf", probability=True),
}
 
results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    results[name] = acc
    print(f"\n{name} Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, preds, target_names=iris.target_names))
 
# ---------------------------------------------------------
# 5. Best Model - Confusion Matrix
# ---------------------------------------------------------
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
preds_best = best_model.predict(X_test_scaled)
 
cm = confusion_matrix(y_test, preds_best)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=iris.target_names, yticklabels=iris.target_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title(f"Confusion Matrix - {best_model_name} (Best Model)")
plt.tight_layout()
plt.savefig("plots/task1_confusion_matrix.png", dpi=150)
plt.close()
 
# ---------------------------------------------------------
# 6. Feature Importance (Random Forest)
# ---------------------------------------------------------
rf = models["Random Forest"]
importances = pd.Series(rf.feature_importances_, index=iris.feature_names).sort_values()
plt.figure(figsize=(7, 4))
importances.plot(kind="barh", color="teal")
plt.title("Feature Importance (Random Forest)")
plt.tight_layout()
plt.savefig("plots/task1_feature_importance.png", dpi=150)
plt.close()
 
print("\n=== SUMMARY ===")
for name, acc in sorted(results.items(), key=lambda x: -x[1]):
    print(f"{name}: {acc*100:.2f}%")
print(f"\nBest Model: {best_model_name} with {results[best_model_name]*100:.2f}% accuracy")
 
# save results for report generation
import json
with open("task1_results.json", "w") as f:
    json.dump({
        "results": results,
        "best_model": best_model_name,
        "best_accuracy": results[best_model_name],
        "class_distribution": df["species"].value_counts().to_dict(),
    }, f, indent=2)
 