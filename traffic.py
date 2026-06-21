import cv2
import numpy as np
import os
import sys
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

#Formatting data to ensure a fixed size input, as neural networks require it to be fixed in size.(Constraints)
EPOCHS = 10
IMG_WIDTH = 30
IMG_HEIGHT = 30
NUM_CATEGORIES = 43
TEST_SIZE = 0.2


def main():

    if len(sys.argv) not in [2, 3]:
        sys.exit("Usage: python traffic.py data_directory [model.h5]")

    print("Loading data...")
    images, labels = load_data(sys.argv[1])
    print("Data loaded.")

    labels = tf.keras.utils.to_categorical(labels)

    # Split the dataset into training and testing sets
    x_train, x_test, y_train, y_test = train_test_split(
        np.array(images), np.array(labels), test_size=TEST_SIZE
    )

    x_train = x_train / 255.0
    x_test = x_test / 255.0

    #Construct and train the neural network
    model = get_model()
    print("Training model...")
    model.fit(x_train, y_train, epochs=EPOCHS)

    #Evaluate the model's performance
    print("Evaluating model...")
    model.evaluate(x_test, y_test, verbose=2)

    #Generate and print the confusion matrix
    predictions = np.argmax(model.predict(x_test), axis=-1)
    true_classes = np.argmax(y_test, axis=-1)
    cm = confusion_matrix(true_classes, predictions)
    print("\nConfusion Matrix:")
    print(cm)

    #Save the model for later use (if an argument was provided)
    if len(sys.argv) == 3:
        filename = sys.argv[2]
        model.save(filename)
        print(f"Model saved to {filename}.")


def load_data(data_dir):
    images = []
    labels = []

    for category in range(NUM_CATEGORIES):
        folder_path = os.path.join(data_dir, str(category))
        if os.path.isdir(folder_path):
            for file in os.listdir(folder_path):
                img_path = os.path.join(folder_path, file)

                # Use cv2 to read the image
                img = cv2.imread(img_path)
                if img is not None:

                    # Resize to 30x30 as required
                    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
                    images.append(img)
                    labels.append(category)

    return images, labels


def get_model():
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu", input_shape=(IMG_WIDTH, IMG_HEIGHT, 3)),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.5),

        tf.keras.layers.Dense(NUM_CATEGORIES, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    main()