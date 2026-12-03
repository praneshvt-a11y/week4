"""Week 4 - House Price Prediction: clean, explore, train & evaluate, save model."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "price_lakhs"
FEATURES = ["area_sqft", "bedrooms", "bathrooms", "age_years", "floor",
            "parking", "distance_to_center_km", "amenities_score", "city_tier"]

# 1. Load ---------------------------------------------------------------
df = pd.read_csv("housing.csv")
print("Raw shape:", df.shape)
print("\nMissing values:\n", df.isna().sum()[df.isna().sum() > 0])

# 2. Clean --------------------------------------------------------------
df = df.drop_duplicates()
q_low, q_high = df["area_sqft"].quantile([0.005, 0.995])
df = df[df["area_sqft"].between(q_low, q_high)]          # drop extreme outliers
print("Clean shape:", df.shape)

# 3. Explore ------------------------------------------------------------
print("\nSummary statistics:\n", df.describe().T.round(2))
corr = df.corr(numeric_only=True)[TARGET].drop(TARGET).sort_values(ascending=False)
print("\nCorrelation with price:\n", corr.round(3))

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].hist(df[TARGET], bins=40, color="#4C78A8")
axes[0].set(title="Price distribution", xlabel="Price (lakhs)")
axes[1].scatter(df["area_sqft"], df[TARGET], s=6, alpha=0.4, color="#F58518")
axes[1].set(title="Area vs price", xlabel="Area (sq ft)", ylabel="Price (lakhs)")
corr.plot.barh(ax=axes[2], color="#54A24B")
axes[2].set(title="Correlation with price")
plt.tight_layout(); plt.savefig("eda.png", dpi=120); plt.close()

# 4. Train --------------------------------------------------------------
X, y = df[FEATURES], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = Pipeline([
    ("impute", SimpleImputer(strategy="median")),   # handles missing values at predict time too
    ("scale", StandardScaler()),
    ("regressor", LinearRegression()),
])
model.fit(X_train, y_train)

# 5. Evaluate -----------------------------------------------------------
pred = model.predict(X_test)
metrics = {
    "r2": round(r2_score(y_test, pred), 4),
    "mae_lakhs": round(mean_absolute_error(y_test, pred), 2),
    "rmse_lakhs": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
    "train_rows": int(len(X_train)), "test_rows": int(len(X_test)),
}
print("\nTest metrics:", metrics)

coefs = pd.Series(model.named_steps["regressor"].coef_, index=FEATURES).sort_values()
plt.figure(figsize=(7, 4.5)); coefs.plot.barh(color="#4C78A8")
plt.title("Feature impact (standardised coefficients)"); plt.tight_layout()
plt.savefig("feature_importance.png", dpi=120); plt.close()

plt.figure(figsize=(5.5, 5.5))
plt.scatter(y_test, pred, s=8, alpha=0.5)
lim = [y.min(), y.max()]; plt.plot(lim, lim, "r--")
plt.xlabel("Actual (lakhs)"); plt.ylabel("Predicted (lakhs)"); plt.title("Actual vs predicted")
plt.tight_layout(); plt.savefig("actual_vs_predicted.png", dpi=120); plt.close()

# 6. Save ---------------------------------------------------------------
ranges = {c: [float(X[c].min()), float(X[c].max()), float(X[c].median())] for c in FEATURES}
joblib.dump(model, "model.pkl")
json.dump({"metrics": metrics, "ranges": ranges}, open("model_info.json", "w"), indent=2)
print("\nSaved model.pkl, model_info.json and charts.")
