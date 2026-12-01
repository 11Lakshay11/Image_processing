import cv2
import numpy as np

# Local Binary Pattern on grayscale image (3x3 neighbourhood)
img = cv2.imread("img.jpg", 0).astype(np.int32)
rows, cols = img.shape
lbp = np.zeros((rows, cols), dtype=np.uint8)

# neighbours clockwise starting from top-left
offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
for i in range(1, rows - 1):
    for j in range(1, cols - 1):
        c = img[i, j]
        code = 0
        for bit, (dx, dy) in enumerate(offsets):
            if img[i + dx, j + dy] >= c:
                code += 2 ** (7 - bit)
        lbp[i, j] = code

cv2.imshow("original", img.astype(np.uint8))
cv2.imshow("LBP", lbp)
cv2.waitKey(0)
cv2.destroyAllWindows()
