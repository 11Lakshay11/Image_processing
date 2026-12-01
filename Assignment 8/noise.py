import cv2
import numpy as np
import matplotlib.pyplot as plt

# noise generated from the PDFs using inverse transform / formulas
# compared against inbuilt numpy generators (python equivalent of imnoise)
img = cv2.imread("img.jpg", 0).astype(np.float64)
shape = img.shape
U = np.random.rand(*shape)          # uniform(0,1) used as base


def uniform_noise(a, b):
    return a + (b - a) * U


def gaussian_noise(mean, sigma):
    # Box-Muller transform
    u1 = np.random.rand(*shape)
    u2 = np.random.rand(*shape)
    z = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)
    return mean + sigma * z


def exponential_noise(a):
    # inverse CDF : z = -ln(1-U)/a
    return -np.log(1 - np.random.rand(*shape)) / a


def erlang_noise(a, b):
    # sum of b exponential variables
    z = np.zeros(shape)
    for i in range(b):
        z += exponential_noise(a)
    return z


def rayleigh_noise(a, b):
    # inverse CDF : z = a + sqrt(-b ln(1-U))
    return a + np.sqrt(-b * np.log(1 - np.random.rand(*shape)))


mine = {
    "Uniform": uniform_noise(-20, 20),
    "Gaussian": gaussian_noise(0, 15),
    "Erlang": erlang_noise(0.2, 3),
    "Exponential": exponential_noise(0.1),
    "Rayleigh": rayleigh_noise(0, 400),
}
inbuilt = {
    "Uniform": np.random.uniform(-20, 20, shape),
    "Gaussian": np.random.normal(0, 15, shape),
    "Erlang": np.random.gamma(3, 1 / 0.2, shape),
    "Exponential": np.random.exponential(1 / 0.1, shape),
    "Rayleigh": np.random.rayleigh(np.sqrt(400 / 2), shape),
}

fig, ax = plt.subplots(5, 4, figsize=(14, 16))
for i, name in enumerate(mine):
    noisy1 = np.clip(img + mine[name], 0, 255)
    noisy2 = np.clip(img + inbuilt[name], 0, 255)
    ax[i, 0].imshow(noisy1, cmap="gray"); ax[i, 0].set_title(name + " (formula)")
    ax[i, 1].hist(mine[name].ravel(), bins=100); ax[i, 1].set_title(name + " histogram (formula)")
    ax[i, 2].imshow(noisy2, cmap="gray"); ax[i, 2].set_title(name + " (inbuilt)")
    ax[i, 3].hist(inbuilt[name].ravel(), bins=100); ax[i, 3].set_title(name + " histogram (inbuilt)")
    ax[i, 0].axis("off"); ax[i, 2].axis("off")
plt.tight_layout()
plt.savefig("noise_output.png")
plt.show()
