import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import VGG16, MobileNet, ResNet50
from tensorflow.keras.applications import vgg16, mobilenet, resnet50
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from dataset import load_data
from task2_custom_cnn import build_custom_cnn

X_tr, y_tr, X_val, y_val, X_te, y_te = load_data()
SIZE = 128   # upscale 64x64 -> 128x128 for pretrained networks


def build_transfer(base_fn, preprocess):
    base = base_fn(weights="imagenet", include_top=False, input_shape=(SIZE, SIZE, 3))
    base.trainable = False
    inp = layers.Input((64, 64, 3))
    x = layers.Resizing(SIZE, SIZE)(inp)
    x = layers.Lambda(preprocess)(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(3, activation="softmax")(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def evaluate(model, X):
    pred = np.argmax(model.predict(X, verbose=0), axis=1)
    return (accuracy_score(y_te, pred),
            precision_score(y_te, pred, average="macro"),
            recall_score(y_te, pred, average="macro"),
            f1_score(y_te, pred, average="macro"))


early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
results = {}

# custom CNN (expects 0-1 input)
custom = build_custom_cnn()
custom.fit(X_tr / 255.0, y_tr, validation_data=(X_val / 255.0, y_val), epochs=60, batch_size=32, callbacks=[early], verbose=2)
results["Custom CNN"] = evaluate(custom, X_te / 255.0)

models = {
    "VGG16": (VGG16, vgg16.preprocess_input),
    "MobileNet": (MobileNet, mobilenet.preprocess_input),
    "ResNet50": (ResNet50, resnet50.preprocess_input),
}
for name, (fn, pre) in models.items():
    print("Training", name)
    m = build_transfer(fn, pre)
    m.fit(X_tr, y_tr, validation_data=(X_val, y_val), epochs=20, batch_size=32, callbacks=[early], verbose=2)
    results[name] = evaluate(m, X_te)

print(f"\n{'Model':12s} {'Accuracy':>9s} {'Precision':>10s} {'Recall':>8s} {'F1':>8s}")
for name, (a, p, r, f) in results.items():
    print(f"{name:12s} {a:9.3f} {p:10.3f} {r:8.3f} {f:8.3f}")
