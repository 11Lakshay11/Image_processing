import cv2
import numpy as np

img = cv2.imread("Assignment 1/img.jpg")

thresh = int(input("Enter value from 0 to 255 to mark a threshold :  "))

ret, binary_image = cv2.threshold(img, thresh, 255, cv2.THRESH_BINARY)

cv2.imshow("Grayscale Image", img)
cv2.imshow("Binary Image", binary_image)

cv2.waitKey(0)
cv2.destroyAllWindows()
