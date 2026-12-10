from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

# Load dataset
data = load_iris()
X = data.data
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Gini model
model1 = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)

model1.fit(X_train, y_train)
pred1 = model1.predict(X_test)

# Entropy model
model2 = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=3,
    random_state=42
)

model2.fit(X_train, y_train)
pred2 = model2.predict(X_test)

print("Gini Accuracy:",
      accuracy_score(y_test, pred1))

print("Entropy Accuracy:",
      accuracy_score(y_test, pred2))

# Visualize both trees
plt.figure(figsize=(16, 6))

plt.subplot(1, 2, 1)
plot_tree(model1, filled=True,
          feature_names=data.feature_names,
          class_names=data.target_names)
plt.title("Decision Tree - Gini")

plt.subplot(1, 2, 2)
plot_tree(model2, filled=True,
          feature_names=data.feature_names,
          class_names=data.target_names)
plt.title("Decision Tree - Entropy")

plt.tight_layout()
plt.show()