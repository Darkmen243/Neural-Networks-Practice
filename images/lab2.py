import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


X, y = make_classification(n_samples=1000, n_features=10, n_informative=8, n_classes=6, random_state=42)

df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(10)])
df['target'] = y

print(df.head())
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=21)

mlp = MLPClassifier(hidden_layer_sizes=(25,10), max_iter=500, random_state=21)

mlp.fit(X_train, y_train)

print("Точность на обучающем наборе: {:.2f}".format(mlp.score(X_train, y_train)))
print("Точность на тестовом наборе: {:.2f}".format(mlp.score(X_test, y_test)))

predictions = mlp.predict(X_test)
print("Предсказания для тестовой выборки:\n", predictions)
print("Тестовая выборка:\n",y_test)
