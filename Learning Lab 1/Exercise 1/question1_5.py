from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt


def load_data():
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    #print(x_train.shape)
    x_train = x_train.reshape(60000, 784)
    x_test = x_test.reshape(10000, 784)

    x_train = layers.Rescaling(1. / 255)(x_train)
    x_test = layers.Rescaling(1. / 255)(x_test)

    y_train = keras.utils.to_categorical(y_train, 10)
    y_test = keras.utils.to_categorical(y_test, 10)

    return x_train, y_train, x_test, y_test

def train_model(x_train, y_train, x_test, y_test):
    model = keras.Sequential()
    #model.add(keras.layers.Dense(256, input_shape = (784,))) old version
    model.add(keras.layers.Dense(256, input_shape = (784,), activation = 'relu'))
    model.add(keras.layers.Dense(10, activation = 'softmax'))
    model.summary()

    model.compile(loss = 'categorical_crossentropy',
                  optimizer = keras.optimizers.RMSprop(), metrics = ['accuracy'])

    history = model.fit(x_train, y_train, batch_size = 128,
                        epochs = 12, verbose = 1, validation_split = 0.2)

    return history

def plot_history(history):
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.title('model accuracy')
    plt.ylabel('accuracy')
    plt.xlabel('epoch')
    plt.legend(['train', 'test'], loc='upper left')

    plt.show()

    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.title('model loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend(['train', 'test'], loc='upper left')

    plt.show()

if __name__ == '__main__':
    x_train, y_train, x_test, y_test = load_data()

    history = train_model(x_train, y_train, x_test, y_test)
    plot_history(history)

