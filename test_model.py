import cv2
import numpy as np
import tensorflow as tf
import os
import random


def main():
    print("Loading model...")
    model = tf.keras.models.load_model('model4.h5')

    test_dir = "GTSRB dataset/Test"

    images = [f for f in os.listdir(test_dir) if f.endswith('.png')]
    if not images:
        print("No PNG images found in the Test directory.")
        return

    random_image = random.choice(images)
    img_path = os.path.join(test_dir, random_image)

    img = cv2.imread(img_path)

    img_resized = cv2.resize(img, (30, 30))
    img_normalized = img_resized / 255.0
    img_reshaped = np.expand_dims(img_normalized, axis=0)

    prediction = model.predict(img_reshaped)
    predicted_class = np.argmax(prediction)

    print(f"\nAI Prediction: Traffic Sign Category {predicted_class}")

    #Resize image to see model result better
    display_img = cv2.resize(img, (100, 100), interpolation=cv2.INTER_NEAREST)

    cv2.imshow(f"Prediction: Class {predicted_class}", display_img)
    print("Press any key on the image window to close it.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()