'''CodeAlpha Data Science Internship
TASK 4: Sales Prediction using Python'''
 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
 
sns.set_style("whitegrid")
rng = np.random.default_rng(7)
 
# ---------------------------------------------------------
# 1. Build / Load Dataset
# ---------------------------------------------------------
n = 200
TV = rng.uniform(0, 300, n)
Radio = rng.uniform(0, 50, n)
Newspaper = rng.uniform(0, 100, n)
 
# Realistic relationship: TV has strongest + diminishing-return effect,
# Radio moderate effect, Newspaper weak/near-noise effect, plus interaction
Sales = (
    6.5
    + 0.045 * TV
    - 0.00004 * TV ** 2
    + 0.19 * Radio
    + 0.0009 * TV * Radio / 10
    + 0.007 * Newspaper
    + rng.normal(0, 1.3, n)
)
Sales = np.clip(Sales, 1, None).round(2)
 
df = pd.DataFrame({
    "TV": TV.round(2),
    "Radio": Radio.round(2),
    "Newspaper": Newspaper.round(2),
    "Sales": Sales,
})
 
print(df.head())
print("\nDataset shape:", df.shape)
print("\nMissing values:\n", df.isnull().sum())
print("\nDescriptive statistics:\n", df.describe().round(2))
 
# ---------------------------------------------------------
# 2. EDA - Correlation & Pairwise relationships
# ---------------------------------------------------------
plt.figure(figsize=(6, 5))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap - Ad Spend vs Sales")
plt.tight_layout()
plt.savefig("plots/task4_correlation.png", dpi=150)
plt.close()
 
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, col, color in zip(axes, ["TV", "Radio", "Newspaper"], ["#1f77b4", "#ff7f0e", "#2ca02c"]):
    ax.scatter(df[col], df["Sales"], alpha=0.6, color=color)
    ax.set_xlabel(f"{col} Advertising Spend ($'000)")
    ax.set_ylabel("Sales ('000 units)")
    ax.set_title(f"Sales vs {col}")
plt.tight_layout()
plt.savefig("plots/task4_scatter.png", dpi=150)
plt.close()
 
# ---------------------------------------------------------
# 3. Train / Test Split
# ---------------------------------------------------------
X = df[["TV", "Radio", "Newspaper"]]
y = df["Sales"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
 
# ---------------------------------------------------------
# 4. Train Models
# ---------------------------------------------------------
lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)
pred_lin = lin_reg.predict(X_test)
 
rf_reg = RandomForestRegressor(n_estimators=200, random_state=42)
rf_reg.fit(X_train, y_train)
pred_rf = rf_reg.predict(X_test)
 
def evaluate(y_true, y_pred, name):
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"\n{name}: R2={r2:.4f} | MAE={mae:.3f} | RMSE={rmse:.3f}")
    return {"r2": r2, "mae": mae, "rmse": rmse}
 
res_lin = evaluate(y_test, pred_lin, "Linear Regression")
res_rf = evaluate(y_test, pred_rf, "Random Forest Regressor")
 
print("\nLinear Regression Coefficients:")
for feat, coef in zip(X.columns, lin_reg.coef_):
    print(f"  {feat}: {coef:.4f}")
print(f"  Intercept: {lin_reg.intercept_:.4f}")
 
# ---------------------------------------------------------
# 5. Actual vs Predicted plot (best model)
# ---------------------------------------------------------
best_name, best_pred, best_res = (
    ("Random Forest Regressor", pred_rf, res_rf)
    if res_rf["r2"] > res_lin["r2"]
    else ("Linear Regression", pred_lin, res_lin)
)
 
plt.figure(figsize=(6, 6))
plt.scatter(y_test, best_pred, color="teal", alpha=0.7)
lims = [min(y_test.min(), best_pred.min()), max(y_test.max(), best_pred.max())]
plt.plot(lims, lims, "r--", label="Ideal Fit")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title(f"Actual vs Predicted Sales - {best_name}")
plt.legend()
plt.tight_layout()
plt.savefig("plots/task4_actual_vs_pred.png", dpi=150)
plt.close()
 
# ---------------------------------------------------------
# 6. Feature importance (Random Forest)
# ---------------------------------------------------------
importances = pd.Series(rf_reg.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(6, 4))
importances.plot(kind="barh", color="darkorange")
plt.title("Feature Importance - Random Forest")
plt.tight_layout()
plt.savefig("plots/task4_feature_importance.png", dpi=150)
plt.close()
 
print(f"\nBest Model: {best_name} (R2={best_res['r2']:.4f})")
 
import json
with open("task4_results.json", "w") as f:
    json.dump({
        "linear_regression": res_lin,
        "random_forest": res_rf,
        "best_model": best_name,
        "coefficients": dict(zip(X.columns, lin_reg.coef_)),
        "intercept": lin_reg.intercept_,
    }, f, indent=2)
 
df.to_csv("task4_dataset.csv", index=False)
 
