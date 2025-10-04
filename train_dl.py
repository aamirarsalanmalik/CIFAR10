# train_cifar_cnn.py
import os
import joblib
import numpy as np
from tensorflow.keras import layers, models, callbacks, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical

# --- Config ---
MODEL_FN = "cifar_cnn_model.h5"
CLASSES_FN = "cifar10_classes.joblib"
BATCH_SIZE = 128
EPOCHS = 3
IMG_SHAPE = (32, 32, 3)
NUM_CLASSES = 10

# --- Class names ---
class_names = ['airplane','automobile','bird','cat','deer',
               'dog','frog','horse','ship','truck']

# --- Load data ---
(x_train, y_train), (x_test, y_test) = cifar10.load_data()
y_train = y_train.flatten()
y_test = y_test.flatten()

# Normalize
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

y_train_cat = to_categorical(y_train, NUM_CLASSES)
y_test_cat = to_categorical(y_test, NUM_CLASSES)

# --- Data augmentation ---
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    zoom_range=0.1
)
datagen.fit(x_train)

# --- Build a simple but effective CNN ---
def build_model(input_shape=IMG_SHAPE, num_classes=NUM_CLASSES):
    model = models.Sequential()
    model.add(layers.Conv2D(32, (3,3), padding="same", activation="relu", input_shape=input_shape))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(32, (3,3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Dropout(0.25))

    model.add(layers.Conv2D(64, (3,3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(64, (3,3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Dropout(0.3))

    model.add(layers.Conv2D(128, (3,3), padding="same", activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2,2)))
    model.add(layers.Dropout(0.4))

    model.add(layers.Flatten())
    model.add(layers.Dense(256, activation="relu"))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))
    return model

model = build_model()
model.compile(optimizer=optimizers.Adam(learning_rate=1e-3),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

model.summary()

# --- Callbacks ---
cb = [
    callbacks.ModelCheckpoint(MODEL_FN, monitor="val_accuracy", save_best_only=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, verbose=1),
    callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1)
]

# --- Train ---
steps_per_epoch = x_train.shape[0] // BATCH_SIZE
history = model.fit(
    datagen.flow(x_train, y_train_cat, batch_size=BATCH_SIZE),
    steps_per_epoch=steps_per_epoch,
    epochs=EPOCHS,
    validation_data=(x_test, y_test_cat),
    callbacks=cb,
    verbose=1
)

# Save final model (best was saved by ModelCheckpoint too)
model.save(MODEL_FN)
joblib.dump(class_names, CLASSES_FN)

# --- Evaluate final model ---
scores = model.evaluate(x_test, y_test_cat, verbose=1)
print(f"Test loss: {scores[0]:.4f}, Test accuracy: {scores[1]:.4f}")
