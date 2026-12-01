import numpy as np
import cv2

img = cv2.imread(("Assignment 2/img.jpg"))

blue, green, red = cv2.split(img)

gray_image = (red.astype(float) + green + blue)/3

gray_image = np.uint8(gray_image)

cv2.imshow("Colored image", img)
cv2.imshow("Gray Image", gray_image)

cv2.waitKey(0)
cv2.destroyAllWindows()