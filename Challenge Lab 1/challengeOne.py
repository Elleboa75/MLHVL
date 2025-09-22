from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

def load_data():
    """
    Function to load the CIFAR-10 dataset, normalize the image data, and convert the
    labels to categorical format.

    - Loads the CIFAR-10 dataset into training and testing sets.
    - Normalizes pixel values from the range [0, 255] to [0, 1].
    - Converts class labels into one-hot encoded vectors (10 categories).

    :return: Tuple containing:
             x_train (numpy.ndarray): Training images, shape (50000, 32, 32, 3), values in [0,1].
             y_train (numpy.ndarray): Training labels in one-hot format, shape (50000, 10).
             x_test (numpy.ndarray): Testing images, shape (10000, 32, 32, 3), values in [0,1].
             y_test (numpy.ndarray): Testing labels in one-hot format, shape (10000, 10).
    """
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

    # Normalize
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Convert labels to categorical data
    y_train = keras.utils.to_categorical(y_train, 10)
    y_test = keras.utils.to_categorical(y_test, 10)

    return x_train, y_train, x_test, y_test

def train_model(x_train, y_train, x_test, y_test):
    """"
    Function to train the model with given parameters.
    :param x_train: (numpy.ndarray): Training images, shape (50000, 32, 32, 3)
    :param y_train: (numpy.ndarray): Training labels, shape (50000, 10).
    :param x_test: (numpy.ndarray): Testing images, shape (10000, 32, 32, 3)
    :param y_test: (numpy.ndarray): Testing labels, shape (10000, 10).
    :return: History object containing training loss and validation loss.
    """

    model = keras.Sequential()
    model.add(keras.layers.Conv2D(filters = 32, kernel_size = (3, 3), activation = "relu", input_shape = (32, 32, 3), padding = "same"))
    model.add(keras.layers.Conv2D(filters = 32, kernel_size = (3, 3), activation = "relu"))

    model.add(keras.layers.MaxPool2D(pool_size = (2, 2)))
    model.add(keras.layers.Dropout(rate = 0.25))

    model.add(keras.layers.Conv2D(filters = 32, kernel_size = (3, 3), activation = "relu"))
    model.add(keras.layers.Conv2D(filters = 32, kernel_size = (3, 3), activation = "relu"))

    model.add(keras.layers.MaxPool2D(pool_size = (2, 2)))
    model.add(keras.layers.Dropout(rate = 0.25))

    model.add(keras.layers.Flatten())
    model.add(keras.layers.Dense(512, activation = "relu"))
    model.add(keras.layers.Dropout(rate = 0.5))
    model.add(keras.layers.Dense(10, activation = "softmax"))

    model.compile(loss = 'categorical_crossentropy',
                  optimizer =
                  keras.optimizers.RMSprop(learning_rate = float(0.0001),
                                           weight_decay = 1e-6)
                  )

    history = model.fit(x_train, y_train, batch_size = 32,
                        epochs = 20, verbose = 1, validation_split = 0.2,
                        validation_data=(x_test, y_test), shuffle = True
                        )

    return history


if __name__ == '__main__':
    x_train, y_train, x_test, y_test = load_data()

    history = train_model(x_train, y_train, x_test, y_test)
    print(history)