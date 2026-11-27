
# Pickling in Python: Saving and Loading Data and Models

**Author:** EVRARD Thomas

## Project Description

This project demonstrates how to serialize and deserialize Python objects using pickle and joblib.

## Project Contents

### Part 1: Python Data Structures
- Save and load lists and dictionaries.
- Files: `fruits.pkl`, `scores.pkl`, `complex_data.pkl`

### Part 2: Student Grade Tracker
- Create a custom GradeTracker class.
- Save and reload student grades.
- Update grades and calculate class averages.
- Files: `ml_course_grades.pkl`, `ml_course_grades_updated.pkl`

### Part 3: Machine Learning Model
- Generate synthetic student study-hour data.
- Train a scikit-learn Linear Regression model.
- Evaluate the model using MSE and R².
- Generate a visualization.
- Files: `study_hours_model.pkl`, `study_hours_model.png`

### Part 4: Joblib
- Save and reload the trained model using joblib.
- Compare predictions from pickle and joblib.
- File: `study_hours_model.joblib`

## Requirements

- Python 3
- NumPy
- Matplotlib
- scikit-learn
- joblib

## How to Run

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the program:

```bash
python main.py
```

The program generates the serialized files and the model visualization.

## Security Note

Only load pickle or joblib files from trusted sources.

## Conclusion

This project demonstrates saving, loading, and reusing Python data structures, custom objects, and machine learning models.
