import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

os.makedirs("data", exist_ok=True)

np.savez(
    "data/mnist.npz",
    x_train=x_train,
    y_train=y_train,
    x_test=x_test,
    y_test=y_test
)

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(28, 28)),
    Dropout(0.3),

    LSTM(64),
    Dropout(0.3),

    Dense(64, activation="relu"),
    Dense(10, activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(
    x_train,
    y_train,
    validation_data=(x_test, y_test),
    epochs=5,
    batch_size=128
)

os.makedirs("models", exist_ok=True)

model.save("models/rnn_model.keras")

print("Model saved successfully")