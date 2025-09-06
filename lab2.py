import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, regularizers
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# --- 1. Загрузка данных ---
file_path = "Big_Data.csv"  # Укажи свой файл
df = pd.read_csv(file_path)

# --- 2. Разделение данных ---
target_column = "Y"  # Название целевого столбца
X = df.drop(columns=[target_column])  # Входные признаки
Y = df[target_column]  # Выходная переменная

# --- 3. Нормализация данных ---
scaler_X = MinMaxScaler()
X_scaled = scaler_X.fit_transform(X)

# --- 4. Разделение на обучающую и тестовую выборки ---
X_train, X_test, Y_train, Y_test = train_test_split(X_scaled, Y, test_size=0.3, random_state=42)

# --- 5. Создание модели ---
model = models.Sequential([
    layers.Dense(40, activation='tanh', input_shape=(X_train.shape[1],)),  # 40 нейронов, tanh
    layers.Dropout(0.2),  # Dropout для предотвращения переобучения
    layers.Dense(1, activation='linear')  # Выходной слой
])

# --- 6. Компиляция модели ---
model.compile(optimizer=optimizers.SGD(learning_rate=0.01), loss='mean_absolute_percentage_error')

# --- 7. Обучение модели ---
history = model.fit(X_train, Y_train, epochs=100, batch_size=32, validation_split=0.2, verbose=1)

# --- 8. Оценка на тестовой выборке ---
test_loss = model.evaluate(X_test, Y_test, verbose=1)
print(f"Средняя абсолютная процентная ошибка (MAPE) на тесте: {test_loss:.2f}%")

# --- 9. Визуализация предсказаний ---
Y_pred = model.predict(X_test)

plt.figure(figsize=(10, 5))

# График потерь
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Обучающая выборка')
plt.plot(history.history['val_loss'], label='Валидация')
plt.xlabel("Эпоха")
plt.ylabel("MAPE (%)")
plt.title("График потерь")
plt.legend()

# График предсказанных значений
plt.subplot(1, 2, 2)
plt.scatter(Y_test, Y_pred, alpha=0.5)
plt.xlabel("Фактические значения")
plt.ylabel("Предсказанные значения")
plt.title("Фактические vs. Предсказанные")

plt.show()
