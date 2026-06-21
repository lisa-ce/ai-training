Terminal Commands:
python traffic.py "GTSRB dataset/Train" model.h5 (TRAIN MODEL)
python test_model.py (TEST MODEL and specify the model name in the code)

Experimental results:

This model achieved an accuracy of 99.15% on the first model run through.

Models after the model1 which is called just model.h5 also achieved 99%+ accuracy on the test set.

Learning curve:

The model showed steady improvement over 10 epochs. In the early epochs (1-4), accuracy climbed from roughly 70% to 90% by epoch 8 and then flattened out hitting 95%+ until ending at 10.

Confusion Matrix for model4:

![img.png](img.png)

For this project, we implemented a Convolutional Neural Network (CNN) with the hyperparameters specified in the code.

Epochs: 10
Optimizer: Adam
Loss Function: Categorical Crossentropy
Test Size: 20% of the dataset (Used when training the model)
Image Size: 30x30 pixels

What worked:

Normalizing the image data by dividing pixel values by 255.0 helped a lot for faster and stabler training.
Using cv2.INTER_NEAREST when scaling images up to better the image clarity of the final image.

What didn't work:

The model failed to load data and crashed with a zero-size array error. The problem was that the dataset the model was looking was not defined to look directly at the training folder.
As such we pointed the model to the correct path and the model worked as intended.

Final Model Structure:

Input: 30x30 pixel images with 3 color channels (RGB)
Conv2D: 32 filters, kernel size (3,3), activation 'relu'
MaxPooling2D: pool size (2,2)
Conv2D: 64 filters, kernel size (3,3), activation 'relu'
MaxPooling2D: pool size (2,2)
Flatten:Converts the 2D matrix into a 1D array
Dropout: 0.5 (50% dropout rate)
