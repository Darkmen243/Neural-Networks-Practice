import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.metrics import mean_absolute_error

true_coeffs = np.array([0.0568, -9.6138, 8.6840, 0.8699, 1.5296])
# Генерация данных (пример)
def generate_data():
    X = np.random.randn(1000, 5)
    y_additive = X @ true_coeffs + np.random.normal(0, 0.1, size=(1000,))
    #y_multiplicative = 2.7956 * np.exp(X @ np.random.uniform(-0.5, 0.5, size=(5,)))
    y_multiplicative = 2.7956 * np.exp(X @ np.random.uniform(-0.5, 0.5, size=(5,))) + np.random.normal(0, 0.1, size=(1000,))
    return X, y_additive, y_multiplicative

X, y_additive, y_multiplicative = generate_data()

# Аддитивная модель
additive_model = keras.Sequential([
    layers.Dense(1, input_shape=(5,), activation='linear')  # Линейная регрессия
])

additive_model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01), loss='mse')
additive_model.fit(X, y_additive, epochs=500, verbose=0)

# Мультипликативная модель
multiplicative_model = keras.Sequential([
    layers.Dense(1, activation='relu'),
    layers.Dense(1, activation='exponential')  # Используем exp для положительного коэффициента
])


multiplicative_model.compile(optimizer='adam', loss='mse')
multiplicative_model.fit(X, y_multiplicative, epochs=500, verbose=0)

# Оценка моделей
additive_pred = additive_model.predict(X).flatten()
multiplicative_pred = multiplicative_model.predict(X).flatten()

# Вычисление ошибок
mae_additive = np.mean(np.abs(additive_pred - y_additive))
relative_error_additive = (mae_additive / np.mean(np.abs(y_additive))) * 100

mae_multiplicative = np.mean(np.abs(multiplicative_pred - y_multiplicative))
relative_error_multiplicative = (mae_multiplicative / np.mean(np.abs(y_multiplicative))) * 100

print(f"Средняя ошибка аддитивной модели: {mae_additive}")
print(f"Относительная погрешность аддитивной модели (%): {relative_error_additive}")
print(f"Средняя ошибка мультипликативной модели: {mae_multiplicative}")
print(f"Относительная погрешность мультипликативной модели (%): {relative_error_multiplicative}")

# Вывод коэффициентов
print(f"Фактические коэффициенты аддитивной модели: {true_coeffs}")
predicted_additive_coeffs = additive_model.layers[0].get_weights()[0].flatten()
print(f"Предсказанные коэффициенты аддитивной модели: {predicted_additive_coeffs}")

predicted_multiplicative_coeff = multiplicative_model.layers[-1].get_weights()[0].flatten()
print(f"Фактический коэффициент мультипликативной модели: {2.7956}")
print(f"Предсказанный коэффициент мультипликативной модели: {predicted_multiplicative_coeff}")