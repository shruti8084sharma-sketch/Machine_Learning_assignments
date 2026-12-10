import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
data = load_iris()
X = data.data
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

depths = [2, 3, 5, None]

train_scores = []
test_scores = []

# Calculate accuracy for each depth
for depth in depths:
    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_scores.append(
        accuracy_score(y_train, model.predict(X_train))
    )

    test_scores.append(
        accuracy_score(y_test, model.predict(X_test))
    )

# Plot graph
labels = ["2", "3", "5", "None"]

plt.plot(labels, train_scores, marker="o",
         label="Training Accuracy")

plt.plot(labels, test_scores, marker="o",
         label="Testing Accuracy")

plt.xlabel("Maximum Tree Depth")
plt.ylabel("Accuracy")
plt.title("Training vs Testing Accuracy")
plt.legend()
plt.grid(True)

plt.show()