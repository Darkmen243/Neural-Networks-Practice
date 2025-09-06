import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

# Фактические коэффициенты
true_coeffs = np.array([0.0568, -9.6138, 8.6840, 0.8699, 1.5296])
true_a = 2.7956  # Фактический коэффициент a

# --- Генерация данных ---
def generate_data(noise_level=0.1):
    X = np.random.randn(1000, 5)  # 5 входных переменных
    
    # Шум для аддитивной модели
    noise_additive = np.random.normal(0, noise_level, size=(1000,))
    y_additive = X @ true_coeffs + noise_additive
    
    # Для мультипликативной модели используем только 3 переменные (X1, X2, X3)
    X_multiplicative = np.abs(X[:, :3]) + 1e-3  # Делаем X положительным
    
    # Шум для мультипликативной модели (мультипликативный)
    noise_multiplicative = np.random.normal(1.0, noise_level, size=(1000,))
    y_multiplicative = true_a * np.prod(X_multiplicative, axis=1) * noise_multiplicative
    
    # Удаляем строки, где y_multiplicative <= 0
    valid_indices = y_multiplicative > 0
    X_multiplicative = X_multiplicative[valid_indices]
    y_multiplicative = y_multiplicative[valid_indices]
    
    return X, y_additive, X_multiplicative, y_multiplicative

# Генерируем данные с разными уровнями шума
datasets = {
    "low_noise": generate_data(noise_level=0.05),
    "medium_noise": generate_data(noise_level=0.1),
}

# --- Функция обучения модели ---
def train_models(X, y_additive, X_multiplicative, y_multiplicative):
    # --- Аддитивная модель ---
    additive_model = keras.Sequential([
        layers.Dense(1, input_shape=(5,), activation='linear', kernel_regularizer=regularizers.l2(0.01))
    ])
    additive_model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01, momentum=0.9), loss='mse')
    additive_model.fit(X, y_additive, epochs=1000, verbose=0)

    # --- Мультипликативная модель ---
    X_log_sum = np.sum(np.log(X_multiplicative), axis=1).reshape(-1, 1)
    y_log = np.log(y_multiplicative)

    multiplicative_model = keras.Sequential([
        layers.Dense(1, input_shape=(1,), activation='linear', kernel_regularizer=regularizers.l2(0.01))
    ])
    multiplicative_model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.01, momentum=0.9), loss='mse')
    multiplicative_model.fit(X_log_sum, y_log, epochs=1000, verbose=0)

    return additive_model, multiplicative_model

# --- Обучение моделей на всех уровнях шума ---
results = {}

for noise_level, (X, y_additive, X_multiplicative, y_multiplicative) in datasets.items():
    print(f"\n=== Обучение моделей при {noise_level.replace('_', ' ')} ===")
    
    # Обучаем модели
    additive_model, multiplicative_model = train_models(X, y_additive, X_multiplicative, y_multiplicative)

    # --- Оценка моделей ---
    additive_pred = additive_model.predict(X).flatten()
    multiplicative_pred_log = multiplicative_model.predict(np.sum(np.log(X_multiplicative), axis=1).reshape(-1, 1)).flatten()
    multiplicative_pred = np.exp(multiplicative_pred_log)  # Обратное преобразование

    # Вычисление ошибок
    mae_additive = np.mean(np.abs(additive_pred - y_additive))
    relative_error_additive = (mae_additive / np.mean(np.abs(y_additive))) * 100

    mae_multiplicative = np.mean(np.abs(multiplicative_pred - y_multiplicative))
    relative_error_multiplicative = (mae_multiplicative / np.mean(np.abs(y_multiplicative))) * 100

    # Предсказанные коэффициенты
    predicted_additive_coeffs = additive_model.layers[0].get_weights()[0].flatten()
    log_a_predicted = multiplicative_model.layers[0].get_weights()[0].flatten()[0]
    a_predicted = np.exp(log_a_predicted)  # Обратное преобразование

    # Сохранение результатов
    results[noise_level] = {
        "mae_additive": mae_additive,
        "relative_error_additive": relative_error_additive,
        "mae_multiplicative": mae_multiplicative,
        "relative_error_multiplicative": relative_error_multiplicative,
        "predicted_additive_coeffs": predicted_additive_coeffs,
        "predicted_a": a_predicted
    }

    # Вывод результатов
    print(f"Средняя ошибка аддитивной модели: {mae_additive}")
    print(f"Относительная погрешность аддитивной модели (%): {relative_error_additive}")
    print(f"Средняя ошибка мультипликативной модели: {mae_multiplicative}")
    print(f"Относительная погрешность мультипликативной модели (%): {relative_error_multiplicative}")
    print(f"Фактический коэффициент a: {true_a}")
    print(f"Предсказанный коэффициент a: {a_predicted}")

# --- Итоговая таблица результатов ---
print("\n=== Итоговые результаты на разных уровнях шума ===")
for noise_level, result in results.items():
    print(f"\n{noise_level.replace('_', ' ').upper()}:")
    print(f"  Аддитивная модель - Ошибка: {result['mae_additive']:.4f}, Погрешность: {result['relative_error_additive']:.2f}%")
    print(f"  Мультипликативная модель - Ошибка: {result['mae_multiplicative']:.4f}, Погрешность: {result['relative_error_multiplicative']:.2f}%")
    print(f"  Предсказанный коэффициент a: {result['predicted_a']:.4f}")
