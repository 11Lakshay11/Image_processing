import cv2
import numpy as np

img = cv2.imread("Assignment 1/img.jpg")

mean_value = np.mean(img)

ret, binary_image = cv2.threshold(img, mean_value, 255, cv2.THRESH_BINARY)

cv2.imshow("Grayscale Image", img)
cv2.imshow("Binary Image", binary_image)

cv2.waitKey(0)
cv2.destroyAllWindows()