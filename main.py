import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Input
from sklearn.preprocessing import StandardScaler

def generate_additive_data(num_samples=200, noise_level=0.1):
    X = np.random.uniform(-10, 10, size=(num_samples, 5))
    coefficients = np.random.uniform(-10, 10, size=5)
    Y = np.dot(X, coefficients) + np.random.normal(0, noise_level, size=num_samples)  # Гауссовский шум
    data = pd.DataFrame(np.column_stack((X, Y)), columns=["X1", "X2", "X3", "X4", "X5", "Y"])
    return data, coefficients

def generate_multiplicative_data(num_samples=200, noise_level=0.1):
    X = np.random.uniform(0, 1, size=(num_samples, 3))
    coefficient = np.random.uniform(0, 10)
    Y = coefficient * np.prod(X, axis=1) + np.random.normal(0, noise_level, size=num_samples)  # Гауссовский шум
    data = pd.DataFrame(np.column_stack((X, Y)), columns=["X1", "X2", "X3", "Y"])
    return data, coefficient

def build_and_train_model(X, Y, input_dim, epochs=500, use_deep=False):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X)

    inputs = Input(shape=(input_dim,))
    
    if use_deep:
        x = layers.Dense(20, activation="relu", kernel_initializer="he_normal")(inputs)
        x = layers.Dense(20, activation="relu", kernel_initializer="he_normal")(x)
        outputs = layers.Dense(1)(x)
    else:
        outputs = layers.Dense(1, activation='linear')(inputs)  # Линейная регрессия

    model = keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=keras.optimizers.Adam(), loss='mse')
    model.fit(X_train, Y, epochs=epochs, batch_size=10, verbose=1)

    return model, scaler

def evaluate_model(model, scaler, X, Y, coeffs=None):
    X_scaled = scaler.transform(X)
    predictions = model.predict(X_scaled).flatten()
    error = np.mean(np.abs(predictions - Y))
    
    if coeffs is not None:
        if len(model.layers) > 1:
            weights = model.layers[-1].get_weights()[0]  # Предпоследний слой
        else:
            weights = model.layers[0].get_weights()[0] 
        weights_mean = np.mean(weights, axis=1).flatten()
        relative_error = np.mean(np.abs((weights_mean - coeffs) / coeffs) * 100)
    else:
        relative_error = None

    return error, relative_error

def main():
    # Генерация данных
    data_add, coeffs_add = generate_additive_data(noise_level=5)
    data_mul, coeff_mul = generate_multiplicative_data(noise_level=0.1)

    data_add.to_csv("data_add_1.csv", index=False)
    data_mul.to_csv("data_mul_1.csv", index=False)

    # Обучение моделей
    model_add, scaler_add = build_and_train_model(data_add.iloc[:, :-1].values, data_add["Y"].values, input_dim=5, epochs=500, use_deep=False)
    model_mul, scaler_mul = build_and_train_model(data_mul.iloc[:, :-1].values, data_mul["Y"].values, input_dim=3, epochs=500, use_deep=True)
    print(f"Количество слоев в модели: {len(model_add.layers)}")
    print(model_add.summary())

    # Оценка моделей
    error_add, rel_err_add = evaluate_model(model_add, scaler_add, data_add.iloc[:, :-1].values, data_add["Y"].values, coeffs_add)
    error_mul, rel_err_mul = evaluate_model(model_mul, scaler_mul, data_mul.iloc[:, :-1].values, data_mul["Y"].values, coeff_mul)

    print("\nСредняя ошибка аддитивной модели:", error_add)
    print("Относительная погрешность аддитивной модели (%):", rel_err_add)
    print("Средняя ошибка мультипликативной модели:", error_mul)
    print("Относительная погрешность мультипликативной модели (%):", rel_err_mul)

    # Генерация зашумленных данных
    delta = 0.1 * np.abs(data_add["Y"].values)
    noise = np.random.uniform(-delta, delta, data_add["Y"].shape)
    data_add["Y"] = data_add["Y"] + noise

    delta_mul = 0.1 * np.abs(data_mul["Y"].values)
    noise_mul = np.random.uniform(-delta_mul, delta_mul, data_mul["Y"].shape)
    data_mul["Y"] = data_mul["Y"] + noise_mul

    data_add.to_csv("data_add_2.csv", index=False)
    data_mul.to_csv("data_mul_2.csv", index=False)

    # Повторное обучение на зашумленных данных
    model_add_noise, _ = build_and_train_model(data_add.iloc[:, :-1].values, data_add["Y"].values, input_dim=5, epochs=500, use_deep=False)
    model_mul_noise, _ = build_and_train_model(data_mul.iloc[:, :-1].values, data_mul["Y"].values, input_dim=3, epochs=500, use_deep=True)

    # Оценка после обучения на зашумленных данных
    error_add_noise, rel_err_add_noise = evaluate_model(model_add_noise, scaler_add, data_add.iloc[:, :-1].values, data_add["Y"].values, coeffs_add)
    error_mul_noise, rel_err_mul_noise = evaluate_model(model_mul_noise, scaler_mul, data_mul.iloc[:, :-1].values, data_mul["Y"].values, coeff_mul)

    print("\nСредняя ошибка после обучения на зашумленных данных (аддитивная модель):", error_add_noise)
    print("Относительная погрешность после обучения на зашумленных данных (аддитивная модель) (%):", rel_err_add_noise)
    print("Средняя ошибка после обучения на зашумленных данных (мультипликативная модель):", error_mul_noise)
    print("Относительная погрешность после обучения на зашумленных данных (мультипликативная модель) (%):", rel_err_mul_noise)

if __name__ == "__main__":
    main()
