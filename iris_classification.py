# CodeAlpha Internship
# Task 1: Iris Flower Classification

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# 1. Load the Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

print("Iris dataset loaded successfully!")
print("Features:", iris.feature_names)
print("Target names:", iris.target_names)


# 2. Create a DataFrame
df = pd.DataFrame(
    X,
    columns=iris.feature_names
)

df["species"] = y

print("\nFirst 5 rows of the dataset:")
print(df.head())


# 3. Check the dataset
print("\nDataset information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

print("\nStatistical summary:")
print(df.describe())


# 4. Visualize the dataset
sns.pairplot(df, hue="species")
plt.show()


# 5. Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 6. Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# 7. Create and train the machine learning model
model = LogisticRegression()

model.fit(X_train, y_train)


# 8. Make predictions
y_pred = model.predict(X_test)


# 9. Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(accuracy)

print("\nAccuracy Percentage:")
print(accuracy * 100, "%")


# 10. Classification report
print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    )
)


# 11. Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Iris Flower Classification - Confusion Matrix")

plt.show()