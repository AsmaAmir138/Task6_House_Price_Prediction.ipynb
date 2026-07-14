import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Create Synthetic House Dataset
np.random.seed(42)
n_samples = 1000

sqft = np.random.normal(2000, 500, n_samples).astype(int)
bedrooms = np.random.randint(1, 6, n_samples)
bathrooms = (bedrooms * 0.75 + np.random.normal(0.5, 0.25, n_samples)).astype(float).round(1)
age = np.random.randint(0, 50, n_samples)
location_score = np.random.uniform(1, 10, n_samples)

price = (sqft * 150) + (bedrooms * 25000) + (bathrooms * 15000) - (age * 1200) + (location_score * 20000) + np.random.normal(0, 15000, n_samples)

df = pd.DataFrame({
    'SqFt': sqft,
    'Bedrooms': bedrooms,
    'Bathrooms': bathrooms,
    'Age': age,
    'LocationScore': location_score,
    'Price': price
})

# 2. Split and Scale
X = df.drop('Price', axis=1)
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Train Model
model = GradientBoostingRegressor(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# 4. Evaluate
preds = model.predict(X_test_scaled)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print(f"MAE: ${mae:,.2f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"R2 Score: {r2:.4f}")

# 5. Plot
plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_test, y=preds, alpha=0.6, color='purple')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linestyle='--')
plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual Price ($)")
plt.ylabel("Predicted Price ($)")
plt.grid(True)
plt.savefig('house_predictions.png')
plt.show()
