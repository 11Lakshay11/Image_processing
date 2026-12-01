import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from dataset import load_data

X_tr, y_tr, X_val, y_val, X_te, y_te = load_data()
X_tr, X_val, X_te = X_tr / 255.0, X_val / 255.0, X_te / 255.0
print("train:", X_tr.shape, "val:", X_val.shape, "test:", X_te.shape)


def build_custom_cnn():
    model = keras.Sequential([
        layers.Input((64, 64, 3)),
        layers.Conv2D(32, 3, padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.GlobalAveragePooling2D(),

        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(3, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


if __name__ == "__main__":
    model = build_custom_cnn()
    model.summary()
    early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
    hist = model.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=60, batch_size=32, callbacks=[early])

    plt.plot(hist.history["loss"], label="train loss")
    plt.plot(hist.history["val_loss"], label="val loss")
    plt.xlabel("epoch"); plt.ylabel("loss"); plt.legend()
    plt.title("Custom CNN - training vs validation loss")
    plt.savefig("custom_cnn_loss.png")
    plt.show()

    # train loss << val loss and val loss rising -> overfitting
    # both losses high -> underfitting
    tr, va = hist.history["loss"][-1], hist.history["val_loss"][-1]
    print(f"final train loss = {tr:.3f}, val loss = {va:.3f}")
    if va - tr > 0.3:
        print("Model is overfitting")
    elif tr > 0.8:
        print("Model is underfitting")
    else:
        print("Model fits well")

    loss, acc = model.evaluate(X_te, y_te)
    print("Test accuracy:", acc)
    model.save("custom_cnn.keras")
