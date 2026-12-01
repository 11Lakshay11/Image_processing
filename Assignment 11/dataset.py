import os
import zipfile
import urllib.request
import numpy as np
from PIL import Image

URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
ROOT = "tiny-imagenet-200"
CLASSES = ["n01443537", "n01629819", "n01641577"]   # goldfish, salamander, bullfrog
PER_CLASS = 200


def load_data(seed=42):
    if not os.path.exists(ROOT):
        if not os.path.exists("tiny-imagenet-200.zip"):
            print("Downloading Tiny ImageNet ...")
            urllib.request.urlretrieve(URL, "tiny-imagenet-200.zip")
        with zipfile.ZipFile("tiny-imagenet-200.zip") as z:
            z.extractall(".")

    X, y = [], []
    for label, cls in enumerate(CLASSES):
        folder = os.path.join(ROOT, "train", cls, "images")
        files = sorted(os.listdir(folder))[:PER_CLASS]
        for f in files:
            img = Image.open(os.path.join(folder, f)).convert("RGB")
            X.append(np.array(img))
            y.append(label)
    X = np.array(X, dtype=np.float32)
    y = np.array(y)

    # 70 / 15 / 15 split (stratified)
    from sklearn.model_selection import train_test_split
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)
    return X_tr, y_tr, X_val, y_val, X_te, y_te
