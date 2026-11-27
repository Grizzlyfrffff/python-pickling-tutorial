
import pickle
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# ============================================================
# PART 1: PICKLING REGULAR PYTHON DATA STRUCTURES
# ============================================================

print("\n=== PART 1: Python Data Structures ===")

favorite_fruits = ["apple", "banana", "mango", "strawberry"]

student_scores = {
    "Alice": 92,
    "Bob": 85,
    "Charlie": 78,
    "Diana": 95,
}

complex_data = {
    "fruits": favorite_fruits,
    "scores": student_scores,
    "metrics": [1.2, 3.4, 5.6, 7.8],
    "active": True,
}

# Save the objects
with open("fruits.pkl", "wb") as file:
    pickle.dump(favorite_fruits, file)

with open("scores.pkl", "wb") as file:
    pickle.dump(student_scores, file)

with open("complex_data.pkl", "wb") as file:
    pickle.dump(complex_data, file)

print("Data saved successfully!")

# Load the objects
with open("fruits.pkl", "rb") as file:
    loaded_fruits = pickle.load(file)

with open("scores.pkl", "rb") as file:
    loaded_scores = pickle.load(file)

with open("complex_data.pkl", "rb") as file:
    loaded_complex_data = pickle.load(file)

print("Loaded fruits:", loaded_fruits)
print("Loaded scores:", loaded_scores)
print("Loaded complex data:", loaded_complex_data)


# ============================================================
# PART 2: PICKLING A CUSTOM CLASS
# ============================================================

print("\n=== PART 2: Student Grade Tracker ===")


class GradeTracker:
    def __init__(self, course_name):
        self.course_name = course_name
        self.student_grades = {}
        self.last_updated = datetime.now()

    def add_grade(self, student_name, grade):
        self.student_grades[student_name] = grade
        self.last_updated = datetime.now()

    def get_average(self):
        if not self.student_grades:
            return 0
        return sum(self.student_grades.values()) / len(
            self.student_grades
        )

    def get_top_student(self):
        if not self.student_grades:
            return None
        return max(
            self.student_grades.items(),
            key=lambda item: item[1],
        )

    def __str__(self):
        return (
            f"GradeTracker for '{self.course_name}' "
            f"with {len(self.student_grades)} students"
        )


ml_course = GradeTracker("Introduction to Machine Learning")

ml_course.add_grade("Alice", 95)
ml_course.add_grade("Bob", 87)
ml_course.add_grade("Charlie", 91)
ml_course.add_grade("Diana", 84)
ml_course.add_grade("Eve", 78)

print(ml_course)
print(f"Class average: {ml_course.get_average():.1f}")

top_student, top_grade = ml_course.get_top_student()
print(f"Top student: {top_student} with grade {top_grade}")

# Save the class instance
with open("ml_course_grades.pkl", "wb") as file:
    pickle.dump(ml_course, file)

print("Grade data saved successfully!")

# Load the saved class instance
with open("ml_course_grades.pkl", "rb") as file:
    loaded_grades = pickle.load(file)

print(loaded_grades)
print(f"Last updated: {loaded_grades.last_updated}")
print(f"Current class average: {loaded_grades.get_average():.1f}")

# Add new grades
loaded_grades.add_grade("Frank", 89)
loaded_grades.add_grade("Grace", 92)
loaded_grades.add_grade("Hannah", 79)

print(
    f"Updated class average with "
    f"{len(loaded_grades.student_grades)} students: "
    f"{loaded_grades.get_average():.1f}"
)

top_student, top_grade = loaded_grades.get_top_student()
print(f"New top student: {top_student} with grade {top_grade}")

# Save the updated object
with open("ml_course_grades_updated.pkl", "wb") as file:
    pickle.dump(loaded_grades, file)


# ============================================================
# PART 3: PICKLING A SCIKIT-LEARN MODEL
# ============================================================

print("\n=== PART 3: Machine Learning Model ===")

np.random.seed(42)

study_hours = np.random.uniform(1, 25, 30).reshape(-1, 1)

test_scores = (
    50
    + 2 * study_hours
    + np.random.normal(0, 5, 30).reshape(-1, 1)
)

model = LinearRegression()
model.fit(study_hours, test_scores)

print("Model trained!")
print(f"Coefficient: {model.coef_[0][0]:.2f}")
print(f"Intercept: {model.intercept_[0]:.2f}")

predictions = model.predict(study_hours)

mse = mean_squared_error(test_scores, predictions)
r2 = r2_score(test_scores, predictions)

print(f"Mean Squared Error: {mse:.2f}")
print(f"R2 Score: {r2:.2f}")

# Plot the results
# Sort hours so the regression line appears in the correct order
sort_indices = np.argsort(study_hours[:, 0])

plt.figure(figsize=(10, 6))
plt.scatter(
    study_hours[:, 0],
    test_scores[:, 0],
    color="blue",
    label="Actual scores",
)
plt.plot(
    study_hours[sort_indices, 0],
    predictions[sort_indices, 0],
    color="red",
    linewidth=2,
    label="Predicted scores",
)
plt.xlabel("Study Hours per Week")
plt.ylabel("Test Score")
plt.title("Study Hours vs. Test Scores")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("study_hours_model.png")
plt.close()

# Save the trained model using pickle
with open("study_hours_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved successfully!")

# Load the saved model
with open("study_hours_model.pkl", "rb") as file:
    loaded_model = pickle.load(file)

new_study_hours = np.array([5, 10, 15, 20]).reshape(-1, 1)
predicted_scores = loaded_model.predict(new_study_hours)

print("\nStudy Hours | Predicted Score")
print("-" * 30)

for hours, score in zip(
    new_study_hours.flatten(),
    predicted_scores.flatten(),
):
    print(f"{hours:11.1f} | {score:.1f}")


def predict_score(hours_studied):
    """Predict a student's score based on study hours."""
    if hours_studied < 0:
        return "Invalid input: study hours cannot be negative"

    hours = np.array([[hours_studied]])
    predicted = loaded_model.predict(hours)[0][0]
    return predicted


print("\nPrediction function test:")
print(f"12.5 hours: {predict_score(12.5):.1f}")
print(f"7.8 hours: {predict_score(7.8):.1f}")
print(f"22 hours: {predict_score(22):.1f}")


# ============================================================
# PART 4: USING JOBLIB
# ============================================================

print("\n=== PART 4: Joblib ===")

joblib.dump(model, "study_hours_model.joblib")
print("Model saved using joblib!")

loaded_model_joblib = joblib.load("study_hours_model.joblib")

test_hours = np.array([[17.5]])

pickle_prediction = loaded_model.predict(test_hours)[0][0]
joblib_prediction = loaded_model_joblib.predict(test_hours)[0][0]

print(f"Pickle prediction: {pickle_prediction:.4f}")
print(f"Joblib prediction: {joblib_prediction:.4f}")
print(
    "Same prediction:",
    np.isclose(pickle_prediction, joblib_prediction),
)

print("\nAll four parts completed successfully!")
