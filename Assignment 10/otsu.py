import cv2
import numpy as np

img = cv2.imread("img.jpg", 0)

hist = np.zeros(256)
for i in range(256):
    hist[i] = np.count_nonzero(img == i)
p = hist / img.size

best_t, best_var = 0, 0
mg = np.sum(np.arange(256) * p)        # global mean
P1, m = 0, 0
for k in range(256):
    P1 += p[k]                          # cumulative sum
    m += k * p[k]                       # cumulative mean
    if P1 == 0 or P1 == 1:
        continue
    var_b = (mg * P1 - m) ** 2 / (P1 * (1 - P1))   # between class variance
    if var_b > best_var:
        best_var, best_t = var_b, k

print("Otsu threshold (mine)  :", best_t)
t_cv, _ = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print("Otsu threshold (opencv):", t_cv)

seg = np.where(img > best_t, 255, 0).astype(np.uint8)
cv2.imshow("original", img)
cv2.imshow("otsu segmented", seg)
cv2.waitKey(0)
cv2.destroyAllWindows()
