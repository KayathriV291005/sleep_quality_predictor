import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("sleep_data.csv")

# Encode target variable
le = LabelEncoder()
data["SleepQuality"] = le.fit_transform(data["SleepQuality"])

# Features and target
X = data.drop("SleepQuality", axis=1)
y = data["SleepQuality"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Model accuracy
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# ---------------- USER INPUT ---------------- #

print("\n--- Sleep Quality Predictor ---")

sleep_duration = float(input("Sleep duration (hours): "))
exercise = float(input("Exercise duration (minutes): "))
screen_time = float(input("Screen time before bed (minutes): "))
stress = int(input("Stress level (0-10): "))

print("Caffeine Intake: 0=None  1=Low  2=Moderate  3=High")
caffeine = int(input("Enter value: "))

interruptions = int(input("Sleep interruptions? (0=No, 1=Yes): "))

user_data = np.array([[sleep_duration, exercise, screen_time,
                       stress, caffeine, interruptions]])

prediction = model.predict(user_data)
result = le.inverse_transform(prediction)

print("\nPredicted Sleep Quality:", result[0])

# Suggestions
if result[0] == "Poor":
    print("Tips:")
    print("- Reduce screen time before bed")
    print("- Try relaxation techniques")
    print("- Maintain consistent sleep schedule")

elif result[0] == "Average":
    print("Tips:")
    print("- Increase exercise duration")
    print("- Reduce caffeine intake")

else:
    print("Great! Keep maintaining your healthy sleep habits 😊")