import pandas as pd
df = pd.read_csv("students.csv")
print (df)
X = df[["Attendance", "Curiosity", "Discussions"]]
y = df ["Target"]
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)
from sklearn.tree import DecisionTreeClassifier
model = DecisionTreeClassifier()
model.fit(X_train, y_train)
print ("Model trained successfully!")
predictions = model.predict(X_test)
print (predictions)
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, predictions)
print("Accuracy:", accuracy)
new_student = [[8,6,1]]
result = model.predict(new_student)
print ("Prediction:", result)
