import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Генерация коэффициентов a1, a2, a3, a4, a5
a_values = np.random.uniform(-10, 10, 5)
print("Сгенерированные коэффициенты:", a_values)

# 2. Генерация обучающей выборки (200+ примеров)
n_samples = 200
X = np.random.uniform(-10, 10, (n_samples, 5))  # 5 входных переменных
Y = np.dot(X, a_values)  # Вычисление Y по формуле Y = sum(ai * Xi)

# Сохранение выборки в CSV-файл
data = pd.DataFrame(X, columns=["X1", "X2", "X3", "X4", "X5"])
data["Y"] = Y
data.to_csv("data_add_1.csv", index=False)

# 3. Создание нейронной сети (линейная регрессия)
model = keras.Sequential([
    layers.Dense(1, input_shape=(5,), activation='linear')  # Линейная регрессия
])

# Компиляция модели
model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01), loss='mse')

# 4. Обучение модели
model.fit(X, Y, epochs=500, batch_size=10, verbose=1)

# 5. Оценка коэффициентов после обучения
predicted_weights = model.layers[0].get_weights()[0].flatten()
print("Предсказанные коэффициенты:", predicted_weights)

# 6. Вычисление метрик погрешности
absolute_error = np.abs(predicted_weights - a_values)
relative_error = np.abs((predicted_weights - a_values) / a_values) * 100
mse = mean_squared_error(a_values, predicted_weights)
mae = mean_absolute_error(a_values, predicted_weights)
rmse = np.sqrt(mse)
relative_rmse = (rmse / np.abs(a_values).mean()) * 100

print("Средняя абсолютная ошибка (MAE):", mae)
print("Среднеквадратичная ошибка (MSE):", mse)
print("Среднеквадратичная относительная ошибка (%):", relative_rmse)
print("Относительная погрешность (%):", relative_error)

# 7. Генерация зашумленных данных
delta = 0.1 * np.abs(Y)  # 10% от уровня Y
noise = np.random.uniform(-delta, delta, Y.shape)
Y_noisy = Y + noise

# Сохранение зашумленных данных в CSV
data_noisy = data.copy()
data_noisy["Y"] = Y_noisy
data_noisy.to_csv("data_add_2.csv", index=False)

# 8. Обучение на зашумленных данных
model.fit(X, Y_noisy, epochs=500, batch_size=10, verbose=1)

# Повторная оценка коэффициентов после обучения на зашумленных данных
predicted_weights_noisy = model.layers[0].get_weights()[0].flatten()
absolute_error_noisy = np.abs(predicted_weights_noisy - a_values)
relative_error_noisy = np.abs((predicted_weights_noisy - a_values) / a_values) * 100
mse_noisy = mean_squared_error(a_values, predicted_weights_noisy)
mae_noisy = mean_absolute_error(a_values, predicted_weights_noisy)
rmse_noisy = np.sqrt(mse_noisy)
relative_rmse_noisy = (rmse_noisy / np.abs(a_values).mean()) * 100

print("После обучения на зашумленных данных:")
print("Средняя абсолютная ошибка (MAE):", mae_noisy)
print("Среднеквадратичная ошибка (MSE):", mse_noisy)
print("Среднеквадратичная относительная ошибка (%):", relative_rmse_noisy)
print("Относительная погрешность (%):", relative_error_noisy)