import cv2
import numpy as np

img = cv2.imread("Assignment 4/img.png")

img = img/255

gamma = float(input("Enter Gamma value : "))

gamma_img = img**gamma

gamma_img = np.uint8(gamma_img*255)

cv2.imshow("Original Image",img)
cv2.imshow("Gamma transformed Image", gamma_img)

cv2.waitKey(0)
cv2.destroyAllWindows()