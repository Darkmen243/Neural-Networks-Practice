import numpy as np
from PIL import Image
import os


GRID_SIZE = 20
SPEED = 0.7  


def initialize_weights(grid_size):
    return np.random.uniform(-0.3, 0.3, (grid_size, grid_size))


def load_image(path):
    img = Image.open(path).convert('L')  
    img = img.resize((GRID_SIZE, GRID_SIZE))  
    img_matrix = np.asarray(img) // 255 
    return img_matrix

def scale_image(img_matrix):
    non_zero_rows = np.any(img_matrix, axis=1)
    non_zero_cols = np.any(img_matrix, axis=0)
    cropped_img = img_matrix[np.ix_(non_zero_rows, non_zero_cols)]
    scaled_img = Image.fromarray(cropped_img * 255).resize((GRID_SIZE, GRID_SIZE), Image.Resampling.LANCZOS)

    return np.asarray(scaled_img) // 255


def predict(img_matrix, weights):
    total_sum = np.sum(img_matrix * weights)
    return 1 if total_sum > 0 else 0


def train_perceptron(img_matrix, weights, target):
    output = predict(img_matrix, weights)
    error = target - output
    weights += SPEED * error * img_matrix
    return weights, error


def save_weights(weights, filename='weights.npy'):
    np.save(filename, weights)


def load_weights(filename='weights.npy'):
    return np.load(filename)


if __name__ == "__main__":
  
    use_saved_weights = input("Хотите загрузить веса? (y/n): ").strip().lower()

    if use_saved_weights == 'y':
        try:
            weights = load_weights('weights.npy')
            print("Веса подгружены правильно.")
        except FileNotFoundError:
            print("Нет сохранённых весов. Инициализация новых.")
            weights = initialize_weights(GRID_SIZE)
    else:
        weights = initialize_weights(GRID_SIZE)
    
    img_matrix = load_image("test_image.png") 
    
    img_matrix = scale_image(img_matrix)
    
    result = predict(img_matrix, weights)
    print(f"Результат: {result} (1 = плюс, 0 = квадрат)")
    
    correct = int(input("Правильный ли был символ? (1 = да, 0 = нет): "))
    
    if not correct:
        target = int(input("Какой символ был правильным? (1 = плюс, 0 = квадрат ): "))
        weights, _ = train_perceptron(img_matrix, weights, target)
        save_weights(weights) 
        print("Веса обновлены и сохранены.")

