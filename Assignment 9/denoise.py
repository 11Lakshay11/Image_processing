import cv2
import numpy as np
from scipy.signal import wiener

img = cv2.imread("img.jpg", 0)
f = img.astype(np.float64)
k = int(input("Enter window size (3 or 5): "))

# Gaussian noise
gauss_noisy = np.clip(f + np.random.normal(0, 20, f.shape), 0, 255)
# Speckle noise  g = f + f*n
speckle_noisy = np.clip(f + f * np.random.normal(0, 0.2, f.shape), 0, 255)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)


for name, noisy in [("gaussian", gauss_noisy), ("speckle", speckle_noisy)]:
    n8 = noisy.astype(np.uint8)
    results = {
        "noisy": n8,
        "wiener": np.clip(wiener(noisy, (k, k)), 0, 255).astype(np.uint8),
        "median": cv2.medianBlur(n8, k),
        "gaussian": cv2.GaussianBlur(n8, (k, k), 0),
        "bilateral": cv2.bilateralFilter(n8, k, 75, 75),
    }
    print("----", name, "noise ----")
    for fname, out in results.items():
        print(f"{fname:10s} PSNR = {psnr(img, out):.2f} dB")
        cv2.imshow(name + " noise - " + fname, out)

cv2.waitKey(0)
cv2.destroyAllWindows()
