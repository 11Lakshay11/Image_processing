import numpy as np
import cv2

img = cv2.imread("Assignment 2/img.jpg")

blue, red, green = cv2.split(img)

wr = float(input("Enter the weightage of red : "))
wb = float(input("Enter the weightage of Blue : "))
wg = float(input("Enter the weightage of Green : "))

gray_image = (wr*red + wg*green + wb*blue)/3

gray_image = np.uint8(gray_image)

cv2.imshow("Colored Image",img)
cv2.imshow("Grayscale image", gray_image)

cv2.waitKey()
cv2.destroyAllWindows()