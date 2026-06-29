import os
import kagglehub
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ===============================
# Download Dataset
# ===============================

path = kagglehub.dataset_download("ashydv/advertising-dataset")

print("Dataset downloaded to:", path)

# Load CSV
csv_file = os.path.join(path, "advertising.csv")
data = pd.read_csv(csv_file)

# ===============================
# Display Dataset
# ===============================

print("\nFirst 5 Rows")
print(data.head())

print("\nDataset Shape")
print(data.shape)

print("\nDataset Information")
print(data.info())

print("\nMissing Values")
print(data.isnull().sum())

# ===============================
# Correlation Heatmap
# ===============================

plt.figure(figsize=(6,5))
sns.heatmap(data.corr(), annot=True, cmap="Blues")
plt.title("Correlation Matrix")
plt.show()

# ===============================
# Features and Target
# ===============================

X = data[['TV', 'Radio', 'Newspaper']]
y = data['Sales']

# ===============================
# Split Dataset
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ===============================
# Train Model
# ===============================

model = LinearRegression()

model.fit(X_train, y_train)

# ===============================
# Predictions
# ===============================

y_pred = model.predict(X_test)

# ===============================
# Evaluation
# ===============================

print("\nModel Performance")

print("MAE :", mean_absolute_error(y_test, y_pred))
print("MSE :", mean_squared_error(y_test, y_pred))
print("RMSE:", mean_squared_error(y_test, y_pred) ** 0.5)
print("R2 Score:", r2_score(y_test, y_pred))

# ===============================
# Predict New Sales
# ===============================

tv = float(input("Enter TV Advertising Budget: "))
radio = float(input("Enter Radio Advertising Budget: "))
newspaper = float(input("Enter Newspaper Advertising Budget: "))

prediction = model.predict([[tv, radio, newspaper]])

print("\nPredicted Sales =", prediction[0])