import json
import numpy as np
from tensorflow import keras
from tensorflow.keras import utils
from tensorflow.keras.callbacks import EarlyStopping


def create_model(input_shape=(224, 224, 3), num_classes=4):
    model = keras.Sequential([
        keras.layers.Flatten(input_shape=input_shape),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


def prepare_data(images, labels, num_classes=4):
    X = np.array(images)
    X = X.reshape(X.shape[0], 224, 224, 3)
    X = X.astype('float32') / 255.0
    y = utils.to_categorical(labels, num_classes=num_classes)
    return X, y


def train_model(model, X_train, y_train, epochs=20, batch_size=32, validation_split=0.1):
    early_stopping = EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True,
        verbose=1
    )

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=[early_stopping],
        verbose=1
    )

    with open('training_history.json', 'w') as f:
        json.dump(history.history, f, indent=2)

    return history


def evaluate_model(model, X_test, y_test):
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=1)
    print(f'Точность: {test_acc:.2%}')
    return test_loss, test_acc

