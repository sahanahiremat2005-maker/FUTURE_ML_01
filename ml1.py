# STEP 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# STEP 2: Load Dataset
data = pd.read_csv("walmart.csv")

# STEP 3: Check Data
print(data.head())

# STEP 4: Convert Date column
data['Date'] = pd.to_datetime(data['Date'], dayfirst=True)

# STEP 5: Sort Data
data = data.sort_values('Date')

# STEP 6: Feature Engineering
data['day'] = data['Date'].dt.day
data['month'] = data['Date'].dt.month
data['year'] = data['Date'].dt.year

# STEP 7: Select Features
X = data[['day', 'month', 'year']]
y = data['Weekly_Sales']

# STEP 8: Train Model
from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X, y)

# STEP 9: Predict Future Sales
future = pd.DataFrame({
    'day': [1, 8, 15, 22, 29],
    'month': [1, 1, 1, 1, 1],
    'year': [2013, 2013, 2013, 2013, 2013]
})

predictions = model.predict(future)

print("\n🔮 Future Sales Predictions:")
for i, pred in enumerate(predictions):
    print(f"Prediction {i+1}: {round(pred,2)}")

# STEP 10: Visualization
plt.figure()
plt.plot(data['Date'], data['Weekly_Sales'])
plt.title("Walmart Sales Over Time")
plt.xlabel("Date")
plt.ylabel("Weekly Sales")
plt.xticks(rotation=45)
plt.show()

# STEP 11: Model Evaluation
from sklearn.metrics import mean_absolute_error

y_pred = model.predict(X)
error = mean_absolute_error(y, y_pred)

print("\n📊 Model Error (MAE):", error)