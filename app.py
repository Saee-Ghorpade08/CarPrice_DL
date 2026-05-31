from flask import Flask, render_template, request
import numpy as np
import joblib
import mysql.connector
from tensorflow.keras.models import load_model

app = Flask(__name__)

# ==========================
# LOAD MODEL & PREPROCESSORS
# ==========================

model = load_model("car_price_model.h5", compile=False)

scaler = joblib.load("scaler.pkl")

encoders = joblib.load("encoders.pkl")

fuel_encoder = encoders["fuel_encoder"]
asp_encoder = encoders["asp_encoder"]

# ==========================
# MYSQL CONNECTION
# ==========================

db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="student",   # CHANGE THIS
    database="car_prediction"
)

cursor = db.cursor()

# ==========================
# ROUTES
# ==========================

@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict_page')
def predict_page():
    return render_template("predict.html")


@app.route('/about')
def about():
    return render_template("about.html")


@app.route('/predict', methods=['POST'])
def predict():

    try:

        fueltype = request.form['fueltype']
        aspiration = request.form['aspiration']

        horsepower = int(request.form['horsepower'])
        enginesize = int(request.form['enginesize'])
        citympg = int(request.form['citympg'])

        # Encode categorical values
        fuel_encoded = fuel_encoder.transform(
            [fueltype]
        )[0]

        asp_encoded = asp_encoder.transform(
            [aspiration]
        )[0]

        # Create feature array
        features = np.array([
            [
                fuel_encoded,
                asp_encoded,
                horsepower,
                enginesize,
                citympg
            ]
        ])

        # Scale input
        features = scaler.transform(features)

        # Predict
        prediction = model.predict(features)

        predicted_price = round(
            float(prediction[0][0]),
            2
        )

        # Save to MySQL
        query = """
        INSERT INTO predictions
        (
            fueltype,
            aspiration,
            horsepower,
            enginesize,
            citympg,
            predicted_price
        )
        VALUES (%s,%s,%s,%s,%s,%s)
        """

        values = (
            fueltype,
            aspiration,
            horsepower,
            enginesize,
            citympg,
            predicted_price
        )

        cursor.execute(query, values)

        db.commit()

        return render_template(
            "result.html",
            prediction=predicted_price
        )

    except Exception as e:

        return f"Error: {str(e)}"


# ==========================
# RUN APP
# ==========================

if __name__ == "__main__":
    app.run(debug=True)