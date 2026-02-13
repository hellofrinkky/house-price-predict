import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pickle

# Load data
df = pd.read_csv('data.csv')

# Features and target
X = df[['size_sqm', 'bedrooms', 'age_years', 'distance_km', 'floor']]
y = df['price_baht']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("=" * 50)
print("MODEL EVALUATION RESULTS")
print("=" * 50)
print(f"R² Score: {r2:.4f}")
print(f"RMSE: {rmse:,.2f} Baht")
print(f"MAE: {mae:,.2f} Baht")
print(f"MSE: {mse:,.2f}")
print("=" * 50)
print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print(f"Total samples: {len(df)}")
print(f"Features: {list(X.columns)}")

# Save model
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("\n✓ Model saved as 'model.pkl'")
