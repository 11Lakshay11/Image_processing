import cv2
import numpy as np

img = cv2.imread("Assignment 4/img.png")

img = img.astype(float)

logged_img = np.log(1+img)

logged_img = cv2.normalize(logged_img,None, 0, 255, cv2.NORM_MINMAX)

logged_img = np.uint8(logged_img)

cv2.imshow("Original Image", img)
cv2.imshow("Log transformed Image",logged_img)

cv2.waitKey(0)
cv2.destroyAllWindows()