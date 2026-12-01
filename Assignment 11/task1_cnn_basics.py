import numpy as np

np.random.seed(0)

# random 3x3 input matrix
x = np.random.randint(0, 10, (3, 3)).astype(np.float64)
print("Input 3x3 matrix:\n", x)

# ---------------- Padding (P = 1) ----------------
xp = np.pad(x, 1, mode="constant")
print("\nPadded (P=1):\n", xp)

# ---------------- Convolution ----------------
kernel = np.random.randn(3, 3)


def conv2d(img, k, stride=1):
    kh, kw = k.shape
    oh = (img.shape[0] - kh) // stride + 1
    ow = (img.shape[1] - kw) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i, j] = np.sum(img[i * stride:i * stride + kh, j * stride:j * stride + kw] * k)
    return out


conv = conv2d(xp, kernel)
print("\nKernel:\n", kernel)
print("\nConvolution output (same size because of padding):\n", conv)

# ---------------- Activations ----------------
relu = np.maximum(0, conv)
sigmoid = 1 / (1 + np.exp(-conv))
print("\nReLU:\n", relu)
print("\nSigmoid:\n", sigmoid)


# ---------------- Pooling (2x2, stride 1) ----------------
def pool(img, size=2, stride=1, fn=np.max):
    oh = (img.shape[0] - size) // stride + 1
    ow = (img.shape[1] - size) // stride + 1
    out = np.zeros((oh, ow))
    for i in range(oh):
        for j in range(ow):
            out[i, j] = fn(img[i * stride:i * stride + size, j * stride:j * stride + size])
    return out


print("\nMax pooling:\n", pool(relu, fn=np.max))
print("\nMin pooling:\n", pool(relu, fn=np.min))
print("\nGlobal average pooling:", np.mean(relu))

# ---------------- Flatten ----------------
flat = relu.flatten()
print("\nFlatten:", flat)

# ---------------- Fully connected (Dense) ----------------
W = np.random.randn(flat.size, 4)
b = np.zeros(4)
dense = flat @ W + b
print("\nDense output (4 units):", dense)

# ---------------- Batch Normalization ----------------
batch = np.random.randn(5, 4) * 3 + 2      # batch of 5 samples, 4 features
mu = batch.mean(axis=0)
var = batch.var(axis=0)
gamma, beta, eps = 1.0, 0.0, 1e-5
bn = gamma * (batch - mu) / np.sqrt(var + eps) + beta
print("\nBatch before BN:\n", batch)
print("BatchNorm output (mean ~0, std ~1):\n", bn)
print("mean:", bn.mean(axis=0), "std:", bn.std(axis=0))

# ---------------- Dropout ----------------
rate = 0.5
mask = (np.random.rand(*dense.shape) > rate)
dropout = dense * mask / (1 - rate)      # inverted dropout
print("\nDropout mask:", mask.astype(int))
print("After dropout:", dropout)

# ---------------- Early Stopping ----------------
val_losses = [0.90, 0.70, 0.55, 0.50, 0.52, 0.51, 0.53, 0.56]
patience, best, wait = 2, np.inf, 0
for epoch, loss in enumerate(val_losses, 1):
    if loss < best:
        best, wait = loss, 0
    else:
        wait += 1
    print(f"epoch {epoch}: val_loss = {loss}  (best = {best}, wait = {wait})")
    if wait >= patience:
        print("Early stopping at epoch", epoch)
        break
