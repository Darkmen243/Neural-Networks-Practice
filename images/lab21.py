import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
cancer = pd.read_csv("https://raw.githubusercontent.com/datasets/breast-cancer/master/data/breast-cancer.csv")

age_mapping = {'20-29': 0, '30-39': 1, '40-49': 2, '50-59': 3, '60-69': 4, '70-79': 5}
cancer['age'] = cancer['age'].map(age_mapping)
tumor_size_mapping = {'0-4': 0, '5-9': 1, '10-14': 2, '15-19': 3, '20-24': 4, '25-29': 5, '30-34': 6, '35-39': 7, '40-44': 8, '45-49': 9, '50-54': 10}
cancer['tumor-size'] = cancer['tumor-size'].map(tumor_size_mapping)
inv_nodes_mapping = {'0-2': 0, '3-5': 1, '6-8': 2, '9-11': 3, '12-14': 4, '15-17': 5, '24-26': 6}
cancer['inv-falsedes'] = cancer['inv-falsedes'].map(inv_nodes_mapping)

cancer['breast-quad'] = pd.factorize(cancer['breast-quad'])[0]
cancer['mefalsepause'] = pd.factorize(cancer['mefalsepause'])[0]
cancer['falsede-caps'] = pd.factorize(cancer['falsede-caps'])[0]
cancer['breast'] = pd.factorize(cancer['breast'])[0]
cancer['irradiat'] = pd.factorize(cancer['irradiat'])[0]
cancer['class'] = pd.factorize(cancer['class'])[0]

y = cancer['class']
X = cancer.drop(['class'], axis=1)
print(cancer.head())


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=21)
mlp = MLPClassifier(hidden_layer_sizes=(25,15), max_iter=1000, learning_rate_init=0.1, random_state=10)
mlp.fit(X_train, y_train)

print("точность на обучающем наборе: {:.2f}".format(mlp.score(X_train, y_train)))
print("точность на тестовом наборе: {:.2f}".format(mlp.score(X_test, y_test)))

predictions = mlp.predict(X_test)
print("Предсказания для тестовой выборки:\n", predictions)
#print("Тестовая выборка:\n",y_test)