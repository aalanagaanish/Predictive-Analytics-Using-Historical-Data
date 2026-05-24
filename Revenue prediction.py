

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score



import pandas as pd

df = pd.read_excel(
    r"c:\Users\anish\Downloads\sales_dashboard_dataset_200.xlsx"
)

print(df.head())

print("Dataset Preview")
print(df.head())



print("\nMissing Values")
print(df.isnull().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Convert Date column to datetime
df['Date'] = pd.to_datetime(df['Date'])



# Extract Month
df['Month'] = df['Date'].dt.month

# Features
X = df[['Quantity', 'Unit_Price', 'Month']]

# Target
y = df['Revenue']



scaler = MinMaxScaler()

X_scaled = scaler.fit_transform(X)

print("\nScaled Features")
print(X_scaled[:5])


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)



model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nPredicted Revenue")
print(y_pred[:5])


mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")

print("MAE :", mae)

print("MSE :", mse)

print("RMSE :", rmse)

print("R2 Score :", r2)


plt.figure(figsize=(12,6))

plt.plot(y_test.values[:50], label='Actual Revenue')

plt.plot(y_pred[:50], label='Predicted Revenue')

plt.title("Actual vs Predicted Revenue")

plt.xlabel("Records")

plt.ylabel("Revenue")

plt.legend()

plt.grid(True)

plt.show()

future_data = pd.DataFrame({
    'Quantity': [5, 8, 3],
    'Unit_Price': [50000, 25000, 7000],
    'Month': [7, 8, 9]
})

future_scaled = scaler.transform(future_data)

future_prediction = model.predict(future_scaled)

print("\nFuture Revenue Prediction")

print(future_prediction)