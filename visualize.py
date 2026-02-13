import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# Load data
df = pd.read_csv('data.csv')
X = df[['size_sqm', 'bedrooms', 'age_years', 'distance_km', 'floor']]
y = df['price_baht']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Load model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# Predictions
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# Create figure with subplots
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('House Price Prediction - Regression Analysis', fontsize=16, fontweight='bold')

# 1. Actual vs Predicted (Training)
axes[0, 0].scatter(y_train, y_pred_train, alpha=0.6, color='blue')
axes[0, 0].plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
axes[0, 0].set_xlabel('Actual Price (Baht)')
axes[0, 0].set_ylabel('Predicted Price (Baht)')
axes[0, 0].set_title('Training Set: Actual vs Predicted')
axes[0, 0].grid(True, alpha=0.3)

# 2. Actual vs Predicted (Testing)
axes[0, 1].scatter(y_test, y_pred_test, alpha=0.6, color='green')
axes[0, 1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0, 1].set_xlabel('Actual Price (Baht)')
axes[0, 1].set_ylabel('Predicted Price (Baht)')
axes[0, 1].set_title('Testing Set: Actual vs Predicted')
axes[0, 1].grid(True, alpha=0.3)

# 3. Residuals (Testing)
residuals = y_test - y_pred_test
axes[0, 2].scatter(y_pred_test, residuals, alpha=0.6, color='purple')
axes[0, 2].axhline(y=0, color='r', linestyle='--', lw=2)
axes[0, 2].set_xlabel('Predicted Price (Baht)')
axes[0, 2].set_ylabel('Residuals (Baht)')
axes[0, 2].set_title('Residual Plot')
axes[0, 2].grid(True, alpha=0.3)

# 4. Feature: Size vs Price
axes[1, 0].scatter(X_test['size_sqm'], y_test, alpha=0.6, label='Actual', color='blue')
axes[1, 0].scatter(X_test['size_sqm'], y_pred_test, alpha=0.6, label='Predicted', color='red')
axes[1, 0].set_xlabel('Size (sqm)')
axes[1, 0].set_ylabel('Price (Baht)')
axes[1, 0].set_title('Size vs Price')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 5. Feature: Distance vs Price
axes[1, 1].scatter(X_test['distance_km'], y_test, alpha=0.6, label='Actual', color='blue')
axes[1, 1].scatter(X_test['distance_km'], y_pred_test, alpha=0.6, label='Predicted', color='red')
axes[1, 1].set_xlabel('Distance from City (km)')
axes[1, 1].set_ylabel('Price (Baht)')
axes[1, 1].set_title('Distance vs Price')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

# 6. Feature Importance (Coefficients)
feature_names = ['Size', 'Bedrooms', 'Age', 'Distance', 'Floor']
coefficients = model.coef_
colors = ['green' if c > 0 else 'red' for c in coefficients]
axes[1, 2].barh(feature_names, coefficients, color=colors, alpha=0.7)
axes[1, 2].set_xlabel('Coefficient Value')
axes[1, 2].set_title('Feature Importance (Coefficients)')
axes[1, 2].axvline(x=0, color='black', linestyle='-', lw=0.5)
axes[1, 2].grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('regression_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Saved: regression_analysis.png")

# Create simple prediction plot
plt.figure(figsize=(10, 6))
all_y = np.concatenate([y_train, y_test])
all_pred = np.concatenate([y_pred_train, y_pred_test])
plt.scatter(all_y, all_pred, alpha=0.5, color='steelblue', edgecolors='black', linewidth=0.5)
plt.plot([all_y.min(), all_y.max()], [all_y.min(), all_y.max()], 'r--', lw=3, label='Perfect Prediction')
plt.xlabel('Actual Price (Baht)', fontsize=12, fontweight='bold')
plt.ylabel('Predicted Price (Baht)', fontsize=12, fontweight='bold')
plt.title('House Price Prediction: Actual vs Predicted', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('prediction_plot.png', dpi=300, bbox_inches='tight')
print("✓ Saved: prediction_plot.png")

print("\n" + "="*50)
print("Graphs saved successfully!")
print("="*50)
print("1. regression_analysis.png - 6 subplots analysis")
print("2. prediction_plot.png - Simple actual vs predicted")
