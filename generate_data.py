"""Generate a synthetic Indian-city housing dataset (housing.csv).

Replace housing.csv with a real dataset (e.g. from Kaggle) if you prefer;
train_model.py only needs the column names listed in FEATURES + the target.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 1500

city_tier = rng.choice([1, 2, 3], size=N, p=[0.35, 0.40, 0.25])  # 1 = metro
area = rng.normal(1250, 400, N).clip(400, 3500).round()
bedrooms = np.clip(np.round(area / 480 + rng.normal(0, 0.6, N)), 1, 6).astype(int)
bathrooms = np.clip(bedrooms - rng.integers(0, 2, N), 1, 5)
age = rng.integers(0, 35, N)
floor = rng.integers(0, 20, N)
parking = rng.integers(0, 3, N)
dist_center = rng.gamma(2.0, 4.0, N).clip(0.5, 40).round(1)
amenities = rng.integers(0, 11, N)  # gym, pool, security, park ... score 0-10

tier_rate = {1: 9500, 2: 6000, 3: 3800}  # Rs per sq ft
base = np.array([tier_rate[t] for t in city_tier]) * area
price = (
    base
    + bedrooms * 150_000
    + bathrooms * 120_000
    + parking * 250_000
    + amenities * 90_000
    + np.minimum(floor, 12) * 25_000
    - age * 45_000
    - dist_center * 60_000
)
price = price * rng.normal(1.0, 0.06, N)           # market noise
price = np.clip(price, 800_000, None)
price_lakhs = (price / 100_000).round(2)

df = pd.DataFrame({
    "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
    "age_years": age, "floor": floor, "parking": parking,
    "distance_to_center_km": dist_center, "amenities_score": amenities,
    "city_tier": city_tier, "price_lakhs": price_lakhs,
})

# Inject realistic messiness so the cleaning step has real work to do
for col in ["age_years", "distance_to_center_km", "amenities_score"]:
    df.loc[rng.choice(N, 30, replace=False), col] = np.nan
df = pd.concat([df, df.sample(15, random_state=1)], ignore_index=True)       # duplicates
df.loc[rng.choice(len(df), 6, replace=False), "area_sqft"] = 25_000          # outliers

df.to_csv("housing.csv", index=False)
print(f"Saved housing.csv with {len(df)} rows")
