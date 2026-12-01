import cv2
import numpy as np

img = cv2.imread("Assignment 5/image_input.png",0)

equalized_img = cv2.equalizeHist(img)

cv2.imshow("Original Image", img)
cv2.imshow("Equalized Image", equalized_img)

cv2.waitKey(0)
cv2.destroyAllWindows()