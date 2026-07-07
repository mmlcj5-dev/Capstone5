# Predicting Bike Rental Demand

Capstone Session 5 for the **MS in AI: Machine Learning using Python** course. The notebook builds regression models to predict hourly bike rental demand (`Rented Bike Count`) from weather and time features.

## Files

| File | Description |
|---|---|
| `Capstone_Session5_BikeRentals.ipynb` | Main notebook — EDA, preprocessing, and regression modeling |
| `FloridaBikeRentals.csv` | Dataset of hourly bike rentals with weather and calendar features |
| `Capstone_Session_5.pdf` | Project brief / session instructions |

## Approach

1. **Data cleaning** — null checks, date parsing, and time-feature extraction (hour, month, weekday)
2. **EDA** — correlation heatmap, target distribution, histograms, box plots, and catplots against categorical features
3. **Preprocessing** — categorical encoding, 80:20 train/test split, standard scaling
4. **Modeling** — Linear, Lasso, and Ridge Regression, compared on R², RMSE, and MAE

## Key Findings

- **Hour of day** is the strongest predictor — demand peaks around 8 AM and 5–6 PM (commuter effect)
- **Temperature** correlates positively with rentals; **rainfall and snowfall** suppress demand sharply even at low levels
- All three linear models score around R² ≈ 0.56, suggesting the underlying relationships are non-linear — tree-based models (Random Forest, XGBoost) are the recommended next step

## Running It

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Capstone_Session5_BikeRentals.ipynb
```
