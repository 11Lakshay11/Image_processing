import cv2
import numpy as np

img = cv2.imread("Assignment 3/img.png")

complement_img = cv2.bitwise_not(img)

cv2.imshow("Original Image", img)
cv2.imshow("COmplement image", complement_img)

cv2.waitKey(0)
cv2.destroyAllWindows()