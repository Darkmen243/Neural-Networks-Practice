import os 
import warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore', category=UserWarning)

import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

# Load Citrus Leaves dataset
dataset, info = tfds.load('citrus_leaves', with_info=True, as_supervised=True)
train_dataset = dataset['train']

# Get the number of classes and the class names
num_classes = info.features['label'].num_classes
class_names = info.features['label'].names

# Split the dataset into training and testing sets (80-20 split)
total_examples = info.splits['train'].num_examples
train_size = int(0.8 * total_examples)

train_dataset = train_dataset.take(train_size)
test_dataset = dataset['train'].skip(train_size)

# Normalize and resize images
def normalize_img(image, label):
    # Ensure image size is consistent
    image = tf.image.resize(image, [256, 256])
    return tf.cast(image, tf.float32) / 255.0, label

train_dataset = train_dataset.map(normalize_img)
test_dataset = test_dataset.map(normalize_img)

# Prepare the datasets
train_dataset = train_dataset.shuffle(1000).batch(32).prefetch(tf.data.AUTOTUNE)
test_dataset = test_dataset.batch(32).prefetch(tf.data.AUTOTUNE)

# Display a sample of the images
plt.figure(figsize=(10, 10))
for images, labels in train_dataset.take(1):
    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images[i])
        plt.title(class_names[labels[i].numpy()])
        plt.axis("off")
plt.show()

# Define the model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(256, 256, 3)),  # Explicit Input layer
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(num_classes)  # Use number of classes from dataset
])

# Compile the model
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# Train the model
history = model.fit(train_dataset, epochs=10, validation_data=test_dataset)

# Evaluate the model on the test set
test_loss, test_acc = model.evaluate(test_dataset)
print("\nTest Accuracy: ", test_acc)

# Plot training and validation accuracy
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.ylim([0, 1])
plt.legend(loc='lower right')
plt.show()

# Display predictions for a batch of images from the test set
for images, labels in test_dataset.take(1):
    y_pred = model.predict(images)
    plt.figure(figsize=(10, 10))
    for i in range(9): 
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy())
        predicted_class = y_pred[i].argmax()
        true_label = class_names[labels[i].numpy()]
        predicted_label = class_names[predicted_class]
        plt.title(f"True: {true_label}, Pred: {predicted_label}")
        plt.axis("off")
    plt.show()
