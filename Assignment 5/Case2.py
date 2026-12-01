import cv2
import numpy as np

img = cv2.imread("Assignment 5/image_input.png",0)
ref = cv2.imread("Assignment 5/image_ref.png",0)

hist_input = cv2.calcHist([img], [0], None, [256], [0,256])
hist_ref = cv2.calcHist([ref], [0], None, [256], [0,256])

cdf_input = np.cumsum(hist_input)
cdf_ref = np.cumsum(hist_ref)

cdf_input = cdf_input/cdf_input[-1]
cdf_ref = cdf_ref/cdf_ref[-1]

mapping = np.zeros(256, dtype=np.uint8)

for i in range(256):
    mapping[i] = np.argmin(np.abs(cdf_input[i]-cdf_ref))

matched_img = mapping[img]

cv2.imshow("Original Image",img)
cv2.imshow("Refrenced Image", ref)
cv2.imshow("Matched image", matched_img)

cv2.waitKey(0)
cv2.destroyAllWindows