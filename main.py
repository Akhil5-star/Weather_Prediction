from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("weather_model.pkl")
le = joblib.load("label_encoder.pkl")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    precipitation = float(request.form["precipitation"])
    temp_max = float(request.form["temp_max"])
    temp_min = float(request.form["temp_min"])
    wind = float(request.form["wind"])

    input_df = pd.DataFrame(
        [[precipitation, temp_max, temp_min, wind]],
        columns=["precipitation", "temp_max", "temp_min", "wind"]
    )

    prediction = model.predict(input_df)
    weather = le.inverse_transform(prediction)[0]

    return render_template("index.html", prediction=weather)

if __name__ == "__main__":
    app.run(debug=True)
