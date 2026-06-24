# Predictive-Modeling-Using-Machine-Learning
Build a model to predict outcomes based on given data.Key Features:Apply algorithms like Linear Regression, Decision Trees, or Random ForestTrain and test models for accuracyVisualize performance using confusion matrices or ROC curvesExpected Outcome:Gain experience in supervised learning and model evaluation
# Project Structure
Predictive-Modeling-Using-Machine-Learning/
│
├── data/
│   └── student_scores.csv
│
├── predictive_model.py
├── requirements.txt
├── README.md
└── report.md
# Python Code (predictive_model.py)
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
data = pd.read_csv("data/student_scores.csv")

# Features and Target
X = data[['Hours']]
y = data['Scores']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# Visualization
plt.scatter(X_test, y_test, color='blue')
plt.plot(X_test, y_pred, color='red')
plt.xlabel("Study Hours")
plt.ylabel("Scores")
plt.title("Linear Regression Prediction")
plt.show()
# Dataset (student_scores.csv)
Hours,Scores
2.5,21
5.1,47
3.2,27
8.5,75
3.5,30
1.5,20
9.2,88
5.5,60
8.3,81
2.7,25
7.7,85
5.9,62
4.5,41
3.3,42
1.1,17
8.9,95
2.5,30
1.9,24
6.1,67
7.4,69
# READ.ME
# Predictive Modeling Using Machine Learning

## Objective
Build a machine learning model to predict student scores based on study hours.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Matplotlib

## Features
- Data preprocessing
- Train-test split
- Linear Regression model
- Performance evaluation
- Prediction visualization

## Results
The model predicts student scores based on study hours with good accuracy.

## How to Run
1. Install dependencies:
   pip install -r requirements.txt

2. Run:
   python predictive_model.py
   # ## Conclusion
This project provides hands-on experience with predictive modeling, machine learning algorithms, and model evaluation techniques.
