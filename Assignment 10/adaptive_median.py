import cv2
import numpy as np

img = cv2.imread("img.jpg", 0)
s_init = int(input("Enter initial window size (odd): "))
s_max = int(input("Enter maximum window size Smax (odd): "))

# add salt and pepper noise
noisy = img.copy()
r = np.random.rand(*img.shape)
noisy[r < 0.1] = 0
noisy[r > 0.9] = 255


def adaptive_median(im, s0, smax):
    pad = smax // 2
    p = np.pad(im, pad, mode="edge")
    out = im.copy()
    rows, cols = im.shape
    for i in range(rows):
        for j in range(cols):
            s = s0
            while True:
                h = s // 2
                win = p[i + pad - h:i + pad + h + 1, j + pad - h:j + pad + h + 1]
                zmin, zmax, zmed = win.min(), win.max(), np.median(win)
                zxy = im[i, j]
                # stage A
                if zmin < zmed < zmax:
                    # stage B
                    out[i, j] = zxy if zmin < zxy < zmax else zmed
                    break
                s += 2
                if s > smax:
                    out[i, j] = zmed
                    break
    return out


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return 10 * np.log10(255 ** 2 / mse)


median = cv2.medianBlur(noisy, s_init)
adaptive = adaptive_median(noisy, s_init, s_max)

print("PSNR noisy           :", round(psnr(img, noisy), 2))
print("PSNR median filter   :", round(psnr(img, median), 2))
print("PSNR adaptive median :", round(psnr(img, adaptive), 2))

cv2.imshow("noisy", noisy)
cv2.imshow("median", median)
cv2.imshow("adaptive median", adaptive)
cv2.waitKey(0)
cv2.destroyAllWindows()
