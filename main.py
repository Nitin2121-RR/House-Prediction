import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, render_template , jsonify
app = Flask(__name__)
model = joblib.load('Model.joblib')
df = pd.read_csv('C:/Users/LENOVO/Downloads/Proper/housing.csv')
@app.route("/api")
def home():
    lati = df['latitude'].tolist()
    longi = df['longitude'].tolist()

    return jsonify({
        'latitude': lati,
        'longitude': longi
    })
@app.route("/")
def index():
    return render_template("index.html")
@app.route("/predict")
def predict_page():
    return render_template("prediction.html") 

@app.route("/predict", methods=["POST"])
def predict():
    longitude = float(request.form.get("longitude"))
    latitude = float(request.form.get("latitude"))
    housing_median_age = float(request.form.get("housing_median_age"))
    total_rooms = float(request.form.get("total_rooms"))
    total_bedrooms = float(request.form.get("total_bedrooms"))
    households = float(request.form.get("households"))
    median_income = float(request.form.get("median_income"))
    population = float(request.form.get("population"))

    prediction = model.predict([[longitude, latitude, housing_median_age, total_rooms, total_bedrooms, population, households, median_income]])
    prediction = round(prediction[0], 2)
    return render_template("result.html", prediction=prediction)
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)

