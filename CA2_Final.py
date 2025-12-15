import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, r2_score
FILE_PATH = r"/content/REAL_TIME_AIR_QUALITY_INDEX.csv"

df = pd.read_csv(FILE_PATH)
df.head()
# Keep required columns
df = df[["pollutant_min", "pollutant_max", "pollutant_avg"]]

# Handle missing values
df.dropna(subset=["pollutant_avg"], inplace=True)
df.fillna(df.mean(numeric_only=True), inplace=True)

# Create pollution category
df["pollution_level"] = df["pollutant_avg"].apply(
    lambda x: "Good" if x <= 30 else ("Moderate" if x <= 60 else "Poor")
)

print("Dataset Prepared Successfully")
print(df.head())
scaler = StandardScaler()
X = df[["pollutant_min", "pollutant_max"]]
y = df["pollution_level"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
dt = DecisionTreeClassifier(criterion="entropy", random_state=42)
dt.fit(X_train, y_train)
print("Decision Tree Accuracy:", accuracy_score(y_test, dt.predict(X_test)))


try:
    # Take user input
    p_min = float(input("Enter Pollutant Minimum value: "))
    p_max = float(input("Enter Pollutant Maximum value: "))

    # Prepare input (NO scaling)
    user_input = np.array([[p_min, p_max]])

    # Predict pollution level
    prediction = dt.predict(user_input)[0]

    print("\nPredicted Pollution Level:", prediction)

except ValueError:
    print("Invalid input. Please enter numeric values only.")

except Exception as e:
    print("Error occurred:", e)
# Save Decision Tree model
joblib.dump(dt, "pollution_decision_tree.pkl")

print("Model saved as pollution_decision_tree.pkl")
