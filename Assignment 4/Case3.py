import cv2
import numpy as np

img = cv2.imread("Assignment 4/img.png")

r1 = int(input("Enter minimum input intensity level (0-255) : "))
r2 = int(input("Enter maximum input intensity level (0-255) : "))

s1 = int(input("Enter minimum output intensity level (0-255) : "))
s2 = int(input("Enter minimum output intensity level (0-255) : "))

output = img.copy()

mask = (img>=r1) & (img<=r2)

output[mask] = s1 + ((img[mask]-r1)*(s2-s1))/(r2-r1)

output = np.uint8(output)

cv2.imshow("Original image", img)
cv2.imshow("Resultant image", output)

cv2.waitKey(0)
cv2.destroyAllWindows()