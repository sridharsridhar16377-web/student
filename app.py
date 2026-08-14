from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
with open("model.pkl", "rb") as file:
    model = pickle.load(file)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get values from form
        study_hours = float(request.form["study_hours"])
        attendance = float(request.form["attendance"])
        previous_marks = float(request.form["previous_marks"])
        assignments = float(request.form["assignments"])
        extracurricular = float(request.form["extracurricular"])

        # Create input array
        features = np.array([[
            study_hours,
            attendance,
            previous_marks,
            assignments,
            extracurricular
        ]])

        # Predict score
        predicted_score = model.predict(features)[0]

        # Performance category
        if predicted_score >= 85:
            performance = "Excellent"
        elif predicted_score >= 70:
            performance = "Good"
        elif predicted_score >= 50:
            performance = "Average"
        else:
            performance = "Poor"

        return render_template(
            "result.html",
            score=round(predicted_score, 2),
            performance=performance
        )

    except Exception as e:
        return render_template("result.html", error=str(e))


@app.route("/about")
def about():
    return render_template("about.html")


if __name__ == "__main__":
    app.run(debug=True)
