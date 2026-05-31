import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load dataset
data = pd.read_csv("CarPrice.csv")

# Select columns
data = data[
    [
        'fueltype',
        'aspiration',
        'horsepower',
        'enginesize',
        'citympg',
        'price'
    ]
]

# Label Encoding
fuel_encoder = LabelEncoder()
asp_encoder = LabelEncoder()

data['fueltype'] = fuel_encoder.fit_transform(
    data['fueltype']
)

data['aspiration'] = asp_encoder.fit_transform(
    data['aspiration']
)

# Features
X = data[
    [
        'fueltype',
        'aspiration',
        'horsepower',
        'enginesize',
        'citympg'
    ]
]

# Target
y = data['price']

# Scaling
scaler = StandardScaler()

X = scaler.fit_transform(X)

# Save scaler and encoders
joblib.dump(scaler, "scaler.pkl")

joblib.dump(
    {
        'fuel_encoder': fuel_encoder,
        'asp_encoder': asp_encoder
    },
    "encoders.pkl"
)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ANN Model
model = Sequential()

model.add(Dense(64, activation='relu', input_shape=(5,)))

model.add(Dense(32, activation='relu'))

model.add(Dense(16, activation='relu'))

model.add(Dense(1))

# Compile
model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

# Train
model.fit(
    X_train,
    y_train,
    epochs=10
)

# Save model
model.save("car_price_model.h5")

print("Model Trained Successfully")