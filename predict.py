import joblib
import pandas as pd

model = joblib.load("model.pkl")

data = pd.DataFrame([{
    "attendance": 85,
    "study_hours": 4,
    "previous_marks": 72,
    "assignment_score": 80,
    "internal_marks": 75,
    "participation": 8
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

print("==============================")
print("STUDENT PERFORMANCE PREDICTION")
print("==============================")
print("Predicted Score:", round(prediction, 2))
print("Performance:", performance)
print("Risk Level:", risk)