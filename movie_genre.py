import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

train_data = []

with open(
    "Genre Classification Dataset/train_data.txt",
    encoding="utf-8"
) as file:

    for line in file:

        parts = line.split(" ::: ")

        if len(parts) >= 4:

            genre = parts[2].strip()
            description = parts[3].strip()

            train_data.append([genre, description])

df = pd.DataFrame(
    train_data,
    columns=["Genre", "Description"]
)

print("\nDataset Loaded Successfully")
print(df.head())

X = df["Description"]
y = df["Genre"]

vectorizer = TfidfVectorizer(stop_words="english")

X = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

models = {

    "Naive Bayes":
        MultinomialNB(),

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "SVM":
        LinearSVC()
}

scores = {}

print("\nModel Accuracy Results:\n")

for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)

    scores[name] = acc

    print(name, "Accuracy:", round(acc * 100, 2), "%")

best_model_name = max(scores, key=scores.get)

best_model = models[best_model_name]

print("\nBest Model:", best_model_name)


plt.figure(figsize=(8, 5))

plt.bar(scores.keys(), scores.values())

plt.title("Model Accuracy Comparison")

plt.xlabel("Models")

plt.ylabel("Accuracy")

plt.ylim(0, 1)

plt.show()

pred = best_model.predict(X_test)

cm = confusion_matrix(y_test, pred)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    cmap="Blues"
)

plt.title("Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()

while True:

    plot = input("\nEnter Movie Plot (type exit to stop): ")

    if plot.lower() == "exit":

        print("Program Ended")

        break

    plot_vec = vectorizer.transform([plot])

    result = best_model.predict(plot_vec)[0]

    print("Predicted Genre:", result)