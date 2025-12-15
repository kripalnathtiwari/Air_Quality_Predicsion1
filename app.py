from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("pollution_decision_tree.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        try:
            p_min = float(request.form["pollutant_min"])
            p_max = float(request.form["pollutant_max"])

            user_input = np.array([[p_min, p_max]])
            prediction = model.predict(user_input)[0]

        except:
            prediction = "Invalid Input"

    return render_template("index.html", result=prediction)

if __name__ == "__main__":
    app.run(debug=True)
