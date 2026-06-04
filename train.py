# Load and Clean data
import pandas as pd

# Load Dataset
df = pd.read_csv(r"C:\Users\user\Desktop\Car_Price_Prediction\car data.csv")

print(df.head())
print(df.info())

# Remove missing values
df.dropna(inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)

# Check cleaned dataset
print(df.shape)

# Step 2: Train Regression Model
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import joblib

# Encode categorical columns
le_fuel = LabelEncoder()
le_trans = LabelEncoder()

df['Fuel_Type'] = le_fuel.fit_transform(df['Fuel_Type'])
df['Transmission'] = le_trans.fit_transform(df['Transmission'])

# Features and Target
X = df[['Year','Present_Price','Kms_Driven',
        'Fuel_Type','Transmission','Owner']]
y = df['Selling_Price']

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
pred = model.predict(X_test)

print("R² Score:", r2_score(y_test, pred))

# Save files
joblib.dump(model,"car_price_model.pkl")
joblib.dump(le_fuel,"fuel_encoder.pkl")
joblib.dump(le_trans,"trans_encoder.pkl")

# Step 3: Visualize Feature Importance
import matplotlib.pyplot as plt

importance = model.feature_importances_

features = X.columns

plt.figure(figsize=(8,5))
plt.barh(features, importance)
plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Feature Importance")
plt.show()