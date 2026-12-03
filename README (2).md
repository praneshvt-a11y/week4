# 🏠 House Price Prediction System (Week 4)

An end-to-end machine learning app that predicts house prices from property features, with a Streamlit web interface.

## What it does
1. **Cleans & explores** the housing data (duplicates, missing values, outliers, correlations)
2. **Trains & evaluates** a Linear Regression model (scikit-learn pipeline: impute → scale → regress)
3. **Saves** the trained model with `joblib`
4. **Serves predictions** through a Streamlit UI

## Results
| Metric | Value |
|---|---|
| R² | 0.94 |
| MAE | ≈ ₹8.1 lakhs |
| RMSE | ≈ ₹10.6 lakhs |

## Tech stack
Python · Pandas · NumPy · Scikit-learn · Matplotlib · Streamlit · Google Colab · GitHub

## Project structure
```
├── generate_data.py     # builds housing.csv (synthetic data)
├── train_model.py       # clean, explore, train, evaluate, save
├── app.py               # Streamlit UI
├── housing.csv          # dataset
├── model.pkl            # trained model
├── model_info.json      # metrics + feature ranges
├── requirements.txt
└── *.png                # EDA and evaluation charts
```

## Run locally
```bash
pip install -r requirements.txt
python generate_data.py     # optional, housing.csv is included
python train_model.py
streamlit run app.py
```

## Deploy
Push to GitHub, then deploy on [Streamlit Community Cloud](https://streamlit.io/cloud) by selecting this repo and `app.py`.

## Note on data
The dataset is synthetic (generated with realistic price relationships for Indian city tiers) so the project is fully reproducible. Swap `housing.csv` for a real dataset with the same columns to retrain.

## Future improvements
Try Random Forest / Gradient Boosting, add more locality features, and compare against the Linear Regression baseline.
