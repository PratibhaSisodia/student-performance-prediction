from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    attendance = float(request.form["attendance"])
    study_hours = float(request.form["study_hours"])
    previous_marks = float(request.form["previous_marks"])
    assignment_score = float(request.form["assignment_score"])
    internal_marks = float(request.form["internal_marks"])
    participation = float(request.form["participation"])

    data = pd.DataFrame([{
        "attendance": attendance,
        "study_hours": study_hours,
        "previous_marks": previous_marks,
        "assignment_score": assignment_score,
        "internal_marks": internal_marks,
        "participation": participation
    }])

    prediction = model.predict(data)[0]

    prediction = max(0, min(100, prediction))

    if prediction >= 75:
        performance = "Excellent"
        risk = "Low"
    elif prediction >= 60:
        performance = "Good"
        risk = "Low"
    elif prediction >= 45:
        performance = "Average"
        risk = "Medium"
    else:
        performance = "Poor"
        risk = "High"

    return render_template(
        "result.html",
        prediction=round(prediction, 2),
        performance=performance,
        risk=risk
    )


if __name__ == "__main__":
    app.run(debug=True)