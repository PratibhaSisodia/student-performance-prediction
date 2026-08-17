import pandas as pd
import numpy as np

np.random.seed(42)

n = 1000

attendance = np.random.randint(50, 101, n)
study_hours = np.round(np.random.uniform(1, 8, n), 1)
previous_marks = np.random.randint(40, 96, n)
assignment_score = np.random.randint(40, 101, n)
internal_marks = np.random.randint(40, 96, n)
participation = np.random.randint(1, 11, n)

final_score = (
    attendance * 0.20
    + study_hours * 2
    + previous_marks * 0.25
    + assignment_score * 0.15
    + internal_marks * 0.25
    + participation * 0.5
)

final_score += np.random.normal(0, 3, n)

final_score = np.clip(final_score, 0, 100)

df = pd.DataFrame({
    "attendance": attendance,
    "study_hours": study_hours,
    "previous_marks": previous_marks,
    "assignment_score": assignment_score,
    "internal_marks": internal_marks,
    "participation": participation,
    "final_score": np.round(final_score, 2)
})

df.to_csv("dataset/student_data.csv", index=False)

print("Dataset created successfully!")
print("Number of students:", len(df))
print("\nFirst 5 records:")
print(df.head())