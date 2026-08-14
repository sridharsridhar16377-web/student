import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load CSV
data = pd.read_csv("students.csv", header=None)

# If the whole CSV was read into one column, split it using commas
if data.shape[1] == 1:
    data = data[0].astype(str).str.split(",", expand=True)

# First row is the header
data.columns = data.iloc[0].str.strip().str.lower()
data = data.iloc[1:].reset_index(drop=True)

# Convert all columns to numbers
for col in data.columns:
    data[col] = pd.to_numeric(data[col], errors="coerce")

# Remove invalid rows
data = data.dropna()

print("Columns:", data.columns.tolist())

# Features
X = data[
    [
        "study_hours",
        "attendance",
        "previous_marks",
        "assignments",
        "extracurricular"
    ]
]

# Target
y = data["final_score"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train
model = LinearRegression()
model.fit(X_train, y_train)

# Save
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model trained successfully!")
print("Model saved as model.pkl")