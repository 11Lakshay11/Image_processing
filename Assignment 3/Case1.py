import cv2
import numpy as np

img = cv2.imread("Assignment 3/img.png")

width = int(input("Enter border width : "))
border = int(input("Enter border color (0-255) : "))

padded_img = cv2.copyMakeBorder(img, width, width, width, width, cv2.BORDER_CONSTANT, value = (border,border,border))

cv2.imshow("without border",img)
cv2.imshow("Bordered Image",padded_img)

cv2.waitKey(0)
cv2.destroyAllWindows()
