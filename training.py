import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# LOAD CLEANED DATASET

df = pd.read_csv("cleaned_ames_housing.csv")

# SELECT FEATURES

X = df[
    [
        "Gr Liv Area",
        "Overall Qual",
        "Garage Cars",
        "Total Bsmt SF"
    ]
]

# TARGET

y = df["SalePrice"]

# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# FEATURE SCALING

scaler = StandardScaler()

x_train = scaler.fit_transform(X_train)

x_test = scaler.transform(X_test)

# MODEL TRAINING

model = LinearRegression()

model.fit(x_train, y_train)

# PREDICTION

y_pred = model.predict(x_test)

# EVALUATION

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("Model Evaluation:\n")

print(f"Mean Absolute Error: {mae}")

print(f"Mean Squared Error: {mse}")

print(f"R2 Score: {r2}")

# SAVE MODEL

pickle.dump(model, open("model.pkl", "wb"))

# SAVE SCALER

pickle.dump(scaler, open("scaler.pkl", "wb"))

print("\nModel and Scaler Saved Successfully")