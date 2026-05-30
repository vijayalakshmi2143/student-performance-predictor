import pandas as pd
from sklearn.linear_model import LinearRegression

# Load data
data = pd.read_csv("student_data.csv")

# Features and target
X = data[["Study_Hours", "Attendance"]]
y = data["Marks"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Get user input
study_hours = float(input("Enter Study Hours: "))
attendance = float(input("Enter Attendance Percentage: "))

# Predict marks
predicted_marks = model.predict([[study_hours, attendance]])

print(f"Predicted Marks: {predicted_marks[0]:.2f}")
import matplotlib.pyplot as plt
plt.scatter(data["Study_Hours"],data["Marks"])
plt.xlabel("study hours")
plt.ylabel("marks")
plt.title("student data performance")
plt.show()