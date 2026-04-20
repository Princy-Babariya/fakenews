from sklearn.linear_model import LinearRegression
import numpy as np

# Simple dataset
X = np.array([[1], [2], [3], [4]])
y = np.array([10, 20, 30, 40])

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict new value
prediction = model.predict([[5]])

# Print clean output (without [])
print("Predicted value:", prediction[0])